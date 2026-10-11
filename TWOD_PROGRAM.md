# FiVo 2+1D — build programme

> ⚠ Paths beginning `Julia/Projects/…` or `Tex/…` name the **private research repository** this
> package is developed in. They are cited for provenance — so a number can be traced to the script
> that produced it — and are not links you can follow from a clone of this package.


Living doc for the 2+1D (transverse Cartesian, boost-invariant Milne) extension of the FiVo bulk
solver, carrying **bulk + charge**: `(T, u^x, u^y, Π, π^{xx}, π^{xy}, π^{yy}, π^{ηη}, n, ν^x, ν^y)`.

Status board is at the bottom. The narrative of *why* belongs here; numbers belong to the gates.

---

## 0. What this is and is not

The production solver (`main.jl`, `src/`) is **1+1D radial Milne**: boost-invariant *and*
azimuthally symmetric. This project adds a sibling `main2D.jl` + `src2d/` that drops the azimuthal
symmetry. It does **not** touch `src/` or `main.jl` — the 1-D production path stays bit-identical so
every published number remains reproducible.

`Julia/FiVo2DIdeal.jl` (`FiVo2DIdeal`, its own submodule since 2026-09-08; it was
`Julia/Projects/FiVoBenchmark/fivo2d.jl`) is a *different* thing: a self-contained
flat-Minkowski Γ-law solver for standard shock-tube benchmarks. It shares the scheme but no code. It
is useful here only as a flat-limit reference.

### The IC caveat — read this before interpreting any result

The repo's current ICs are **azimuthally symmetric by construction**, and the symmetry is imposed
*upstream of FiVo*: `Julia/Projects/ALICE_IC_Creation/MCGCollisionDensity.jl:34` deposits each binary
collision as `azimuthal_gauss(r, ρ, w)` — the φ-average of a unit Gaussian. `data/initial_profiles_physical.csv`
is `r,T0,alpha0` on 1002 radial points. MonteCarloGlauber's 2-D participant field `evt(x,y)` exists
and is documented (`MCGCollisionDensity.jl:4`) but is discarded.

Consequence: **running the current ICs in 2+1D is a validation exercise, not a physics result.** The
2-D answer must reproduce the 1-D answer. That is milestone G4 below and it is the single most
valuable gate in the ladder — but it produces no new physics. New physics needs the φ-averaging
removed from the IC builder, which is a separate and much smaller job (tracked as F1).

---

## 1. Geometry and the conservative form

Coordinates `x^μ = (τ, x, y, η)`, metric `g_{μν} = diag(-1, 1, 1, τ²)`, `√-g = τ`.
Boost invariance: `∂_η = 0`, `u^η = 0`. Non-zero Christoffels: `Γ^τ_{ηη} = τ`, `Γ^η_{τη} = 1/τ`.

`u^μ = (u^τ, u^x, u^y, 0)` with `u^τ = sqrt(1 + (u^x)² + (u^y)²)`.

Using `∇_μ A^μ = (1/τ) ∂_μ (τ A^μ)` and `∇_μ T^{μν} = (1/τ)∂_μ(τ T^{μν}) + Γ^ν_{μλ}T^{μλ}`:

| conserved | definition | x-flux | y-flux | source |
|---|---|---|---|---|
| `D̃` | `τ J^τ` | `τ J^x` | `τ J^y` | `0` |
| `S^x` | `T^{τx}` | `T^{xx}` | `T^{xy}` | `-S^x/τ` |
| `S^y` | `T^{τy}` | `T^{xy}` | `T^{yy}` | `-S^y/τ` |
| `E` | `T^{ττ}` | `T^{τx}` | `T^{τy}` | `-(E + P + Π + τ²π^{ηη})/τ` |

**This matches the 1-D code's conventions exactly** (`src/primrec.jl:778-780`, `src/fluxes.jl`
`source_cell_fast_col!`): only `D` carries the explicit `τ` weight; the `τ` factor for `E`, `S` is
absorbed into the geometric source. Verified against the 1-D energy source
`-(E + (P+Π) + τ²π^{ηη})/τ`, which is reproduced term for term.

**What disappears relative to 1-D radial:** the `+(P + Π + r²π^{φφ})/r` momentum source, the
`1/r ∂_r(r F)` flux weighting (`src/rhs.jl:266-280`), the `r=0` axis and its odd-parity ghost
reflection, and the `π^r_r = π^φ_φ` axis-regularity patch (`src/boundary_conditions.jl:20-30`).
2-D Cartesian Milne is geometrically *simpler* than 1-D cylindrical Milne.

### Fluxes

`T^{μν} = w_eff u^μu^ν + (P+Π) g^{μν} + π^{μν}`, `w_eff = e + P + Π`, `J^μ = n u^μ + ν^μ`.

```
T^{xx} = w_eff (u^x)² + P + Π + π^{xx}      T^{τx} = w_eff u^τ u^x + π^{τx}
T^{yy} = w_eff (u^y)² + P + Π + π^{yy}      T^{τy} = w_eff u^τ u^y + π^{τy}
T^{xy} = w_eff u^x u^y + π^{xy}             T^{ττ} = w_eff (u^τ)² - P - Π + π^{ττ}
```

---

## 2. The shear sector — the one real derivation

Symmetric `π^{μν}`, traceless, orthogonal to `u`. Boost invariance kills every η-mixed component
(`π^{τη} = π^{xη} = π^{yη} = 0`, odd under `η → -η`). That leaves 7 components
(`ττ, τx, τy, xx, xy, yy, ηη`) constrained by 3 orthogonality relations plus 1 trace ⇒
**3 independent dofs**, the same count Fluidum uses (`piyy, pizz, pixy`).

With `u_τ = -u^τ`, `u_x = u^x`, `u_y = u^y`:

**Orthogonality** `u_μ π^{μν} = 0`:
```
π^{τx} = (u^x π^{xx} + u^y π^{xy}) / u^τ
π^{τy} = (u^x π^{xy} + u^y π^{yy}) / u^τ
π^{ττ} = (u^x π^{τx} + u^y π^{τy}) / u^τ
       = [ (u^x)² π^{xx} + 2 u^x u^y π^{xy} + (u^y)² π^{yy} ] / (u^τ)²
```
(the `ν = η` relation is satisfied identically.)

**Tracelessness** `g_{μν}π^{μν} = 0`:
```
τ² π^{ηη} = π^{ττ} - π^{xx} - π^{yy}
```

**Why `π^{xx}` is the safe one to eliminate.** Substituting and using
`(u^x)² - (u^τ)² = -(1 + (u^y)²)`:
```
π^{xx} = [ 2 u^x u^y π^{xy} + (u^y)² π^{yy} - (u^τ)² (π^{yy} + τ² π^{ηη}) ] / (1 + (u^y)²)
```
The denominator is `≥ 1` for any flow — never singular. This is why Fluidum stores `(yy, zz, xy)`
and not `xx`.

### Decision: store 4, project to 3

We store **`π^{xx}, π^{xy}, π^{yy}, π^{ηη}`** (one redundant), advect them as scalars exactly as the
1-D code advects `piR, piEta`, and after each relaxation substep project onto the constraint surface.

Rationale:
- **x↔y symmetry stays manifest.** The 3-dof closure singles out `x`, so an azimuthally symmetric IC
  would develop a truncation-level `x`/`y` asymmetry from the *closure*, not the physics. Since G4
  (the reproduction gate) is exactly a symmetric-IC test, a formulation that breaks the symmetry by
  construction would poison the most important measurement in the ladder.
- **The redundancy is a free correctness monitor.** The constraint residual
  `R = (-π^{ττ} + π^{xx} + π^{yy} + τ²π^{ηη}) / |π|` is a per-cell diagnostic that should sit at
  round-off. A drifting `R` is an early warning nothing else in the scheme provides. It becomes a
  gate, in the house style.
- Cost is one extra advected scalar out of eleven fields.

The projection is cross-checked against the closed form above (they must agree to round-off when the
constraint is already satisfied).

---

## 3. The charge sector

`u_μ ν^μ = 0` ⇒ `ν^τ = (u^x ν^x + u^y ν^y) / u^τ`, so `J^τ = n u^τ + (u^x ν^x + u^y ν^y)/u^τ`.
The 1-D code's `D = n u^τ + v ν^r` (`src/primrec.jl:773`) is the `u^y = 0` case. ✓

Open item (**D2**): the 1-D relaxation carries a covariant NS drive with a temporal piece,
`∇^⟨r⟩α = u_τ² ∂_r α + u^r u^τ ∂_τ α` (`src/dissipation.jl`, `work.alpha_prev`). The comment there
records that dropping `∂_τ α` left `ν^r` **≈2× under-driven** against Fluidum. The 2-D analogue
`∇^⟨i⟩α = Δ^{iμ}∂_μ α` must be *derived*, not pattern-matched, and gated the same way.

---

## 4. Primitive recovery — the schedule risk

1-D solves a 3-unknown Newton on `(yT=log T, φ=(μ-m)/T, y=asinh u^r)`
(`src/primrec.jl:94` `evalF_ideal_phi_diff_visc!`):
```
F1 = n u^τ + v ν^r - D
F2 = w_eff u^τ u^r + π^{τr} - S_r
F3 = w_eff (u^τ)² - P - Π + π^{ττ} - E
```
In 1-D the stored parametrisation makes `π^{τr} ∝ u^τ u^r`, so the shear contribution to momentum is
**collinear with u by construction**. In 2-D with `π^{xy} ≠ 0` that collinearity is gone: the flow
*direction* becomes a genuine unknown. The system goes to **4 unknowns** `(yT, φ, u^x, u^y)`:
```
F1 = n u^τ + (u^x ν^x + u^y ν^y)/u^τ - D
F2 = w_eff u^τ u^x + π^{τx} - S^x
F3 = w_eff u^τ u^y + π^{τy} - S^y
F4 = w_eff (u^τ)² - P - Π + π^{ττ} - E
```
The 1-D guards that make this robust (`Y_CAP` on a scalar rapidity, the `|y| ≤ 1e-12` degenerate
branch, `copysign` seeding off `sign(Sr)`) do not generalise directly. Expect this file to consume a
disproportionate share of the effort. Needs a `solve4x4` to sit beside `solve3x3_gauss!`
(`src/utils.jl:33`).

---

## 5. Reuse map

Reused **unchanged** from `src/` (~1,800 lines): `eos.jl`, `constants.jl`, `utils.jl`,
`relaxation_laws.jl`, `runtime_flags.jl`, `logging_setup.jl`, and the transport-coefficient models in
`primitives.jl` (`QGPViscosity`, `SimpleBulkViscosity`, `LocalThermo`).

Reused **with interface adaptation**: `timestepper.jl` (411 lines, only 2 references to `grid.rC`,
both in error messages — it operates on `(a,i)` matrices and is index-agnostic), `mood.jl`,
`diagnostics.jl`, `work.jl`. **The state is already stored on a flat cell index everywhere**, so with
`i = (ix-1)*Nytot + iy` the RK stages, MOOD repair, primfail plumbing and work arrays carry over with
their shapes unchanged. This is the single biggest reason the port is tractable.

**Rewritten** in `src2d/`: `grid2d.jl`, `state_layout2d.jl`, `shear2d.jl`, `primrec2d.jl`,
`fluxes2d.jl`, `rhs2d.jl`, `bc2d.jl`, `reconstruction2d.jl`, `dissipation2d.jl`, `io2d.jl`.

---

## 6. Validation ladder

| gate | test | criterion |
|---|---|---|
| G0 | Bjorken — uniform transverse, ideal and viscous | exact; error at round-off |
| G1 | Constraint residual `R` on every gate | at round-off, non-drifting |
| G2 | Gubser ideal + viscous | analytic. Note Gubser is *also* azimuthally symmetric — tests the 2-D machinery, not azimuthal structure. **IDEAL Gubser IMPLEMENTED as G1 (§6k), 2nd order, 13/13. VISCOUS Gubser still open** — it needs the semi-analytic de Sitter ODE solution, which is not written. |
| G3 | flat-Minkowski limit vs `FiVo2DIdeal`: 2-D Riemann, cylindrical explosion, sound | matches the existing 42-PASS benchmark values |
| **G4** | **reproduction gate** — 2-D run seeded from `data/initial_profiles_physical.csv` vs the 1+1D production run | radial profiles at truncation error; azimuthal variance at round-off; x↔y asymmetry at round-off |
| G5 | conservation of `∫ τ dV` of `D` and `E` | at round-off over the full run |
| G6 | symbolic: FiVo-2D vs `two_d_viscous_HQ_matrix`, in the style of `verify_fivo_vs_fluidum_1st_moment.wl` | same continuum equations term by term |
| G7 | genuinely non-symmetric IC (b≠0) | runs to completion; `ε₂ → v₂` right sign and magnitude |

G4 is the money gate. G6 is the strongest correctness argument and is cheap once the algebra is written down.

---

## 6c. P2/P3 findings

### The 1-D shear NS target is exact, and it looked as though it wasn't

`src/shear_tensor.jl`'s `shear_NS_target_contravariant` builds `σφ = u^r/r - θ/3`,
`ση = u^τ/τ - θ/3` with no acceleration term `u^i Du^j`. That is not an approximation: the 1-D
solver evolves only `π^φ_φ` and `π^η_η` and reconstructs `π^r_r` by tracelessness, and for those two
components `u^φ = u^η = 0`, so the acceleration term vanishes identically.

In 2-D the stored components are LAB-frame `π^{xx}, π^{xy}, π^{yy}` with `u^i ≠ 0`, so the term is
genuinely present and is carried. Gate G2b measures the reduction: `π_NS^{yy}` against the 1-D
`π_NS^{φ}_{φ}` on the symmetry axis agrees at **exactly 0.0**.

### The projected comoving derivative

`Δ^{ij}_{αβ}Dπ^{αβ} = Dπ^{ij} - u^ic^j - u^jc^i` with `c^j = π^{jβ}Du_β`; the trace part of the
projector drops out entirely because `g_{αβ}π^{αβ} = 0`. Same structure for the charge current:
`Δ^i_ν Dν^ν = Dν^i - u^i(ν·a)`. Both corrections vanish at `u^i = 0`, which is again why the 1-D code
does not carry them for the components it evolves.

Writing that out is what surfaced **D5** (above): the 1-D code's version of this term for `ν` uses
`Dy = (∂_τu^r + u^r∂_ru^r)/u^τ`, but `Dy = u^τ∂_τy + u^r∂_ry = ∂_τu^r + (u^r/u^τ)∂_ru^r`. The
`∂_τ` piece appears to carry a spurious `1/u^τ`. **Not measured, not acted on.**

### The recovery tolerance was set below what an FD Jacobian can reach

The first realistic (elliptic, non-symmetric) run showed a **1.5-3% primfail rate** and three of five
sector configurations **aborting** near τ ≈ 4.5. Two false leads before the real cause:

1. "They must be vacuum cells" — every flagged cell read `T = T_MIN`. But that is the FALLBACK
   writing `T_MIN` after a failure, not the cause. Instrumented properly: `vacuum = 0`, so none of
   them took the vacuum branch. (The counter now separates the two, which is worth having anyway.)
2. "The line search is failing" — true, but a symptom. Representative failure:
   `PRR_LINESEARCH_FAILED` at `resnorm = 1.14e-14`. A converged state cannot be improved, so the
   backtracking search necessarily stalls at the floor; returning `false` there discarded good cells.
   Fixed by always falling through to residual acceptance, as `src/primrec.jl` does — **and that
   alone changed nothing**, because the residual test rejected too.

The actual cause: `tol_res = 1e-14` on the row-scaled max-norm sits AT the achievable floor. The
Jacobian is finite-difference, relative accuracy ~1e-10 (h² truncation + eps/h roundoff at h=1e-6),
so the residual bottoms out around 1e-14 and bounces. Set to **1e-12**.

| | before | after |
|---|---|---|
| primfail rate (5 sector configs) | 1.38 - 2.99% | **0.000%** in all five |
| configurations completing | 2 of 5 | **5 of 5** |
| steps to τ=6 (spread across configs) | 119 - 271 | 147 - 148 |
| round-trip recovery accuracy | ~1e-14 | ~1e-12 |

The cost is three orders of accuracy that nothing needs: 1e-12 is still tighter than the 1-D
production solver at the dilute edge (2.15e-12) and ten orders below any quoted number. The
round-trip gates measure it rather than assuming it.

### 6d. P4/P5: what the production IC actually needed

The bare scheme passed every controlled gate and then **failed on the first step** of the real IC.
Three distinct causes, each found by measurement rather than guessed:

1. **No floors.** The production IC tapers T to `T_MIN = 1e-20`, so the outer grid starts below the
   energy floor. Ported `enforce_floors_2d!` + `enforce_S_energy_constraint_2d!` from `src/floors.jl`
   (the S-bound rescales the VECTOR `(S^x,S^y)`, preserving direction — scaling components
   separately would manufacture flow along an axis). After this the run completed with L2 = 2.0e-4.
2. **A vacuum cut is needed, and the `1e6` multiplier does not transfer.** Cells in the box CORNERS
   (`r > rmax`, a region the 1-D radial grid does not have at all) sit at T ≈ 16-40 MeV, where
   `e(T)` falls five orders per 10 MeV and the lattice-HRG fit is a wild extrapolation. Added a
   cut stated as a TEMPERATURE. First attempt applied the 1-D's near-vacuum `1e6×` factor to it,
   giving a blanking threshold of 0.74 that wiped out most of the fireball — caught immediately as
   **L2 = 0.32**. The factor is calibrated against the hard floor, not a physical energy.
3. **Failures poisoned the warm-start cache.** On failure the code stored the fallback state
   (`T_MIN`) into `work.x0_*`. `log(T_MIN)` is finite, so the next step accepted it as a guess and
   skipped `seed_from_conserved_2d` — starting the Newton 37 e-folds below the answer. A single
   failure was self-sustaining. Storing `NaN` on failure cut residual primfails **5.5×** with the
   answer unchanged to four digits.

**The cut is demonstrably inert.** Measured at N=200 against the 1-D run: `T_vac_cut` = 0.02 / 0.05 /
0.09 gives L2 = 4.670e-4 / 4.640e-4 / 4.702e-4 — 1.3% relative across a 4.5× change — while residual
primfails fall 3760 → 564 → 24. Operating point 0.05, three times below freeze-out.

### 6e. The transport convention was inverted — and the charge sector is still open

**Fixed.** `main.jl` defaults to `advect_* = false, relax_advect_* = true`
(main.jl:540-564): the dissipative dofs are transported by UPWINDING INSIDE the relaxation substep,
not as passive scalars through the finite-volume flux. All three of my sectors had it backwards, and
the relaxation transport was never implemented. Correcting it improved charge conservation on the
production IC by **128×** (dQ 1.14e-1 → 8.9e-4, and 3.6e-7 with all sectors on).

**D6 — CLOSED.** With diffusion on the production IC the charge sector produced ~5e4 recovery
failures and an x↔y asymmetry of **1.0**, while shear and bulk were clean on the same IC. The 1-D
solver on that IC with diffusion is clean (charge conserved to 5e-16), so it was a 2-D defect.

**Mechanism.** The failures sat at the fluid-vacuum interface. There the charge row
`n u^τ + ν^τ = D` is nearly DEGENERATE: `n` depends exponentially on `φ`, so a tiny error in `D`
swings `φ` wildly, `α = μ/T` with it, and `ν_NS = -κ ∇α` feeds straight back into that same row.
Measured in the tail: **|∇α| = 119 per fm** and **|ν|/n = 418**. Shear and bulk are immune because
their targets are gradients of `u` and `T`, which stay smooth there.

**Fix: the density-gated vacuum ramp**, the same device `main2IS2.jl:_vacuum_weight` applies
(`FIVO_VACUUM_N_LO = 1e-6`, `_N_HI = 2e-3`, Pb+Pb production values). Below `n_lo` the current is
held at zero; between lo and hi its NS drive ramps in linearly.

| production IC, N=150 | before | after |
|---|---|---|
| diffusion only: primfails / x↔y | 44548 / **1.00** | 4464 / **1.3e-13** |
| all sectors: primfails / x↔y | 18910 / **1.00** | 6304 / **3.8e-11** |
| G3 closed-domain charge drift | 9.1e-16 | 3.6e-15 |
| G3 outflow charge drift | 1.3e-8 | **1.9e-9** |

**Four hypotheses were tested before this one; two were real bugs, two were not:**
1. inverted transport convention — a real bug (§ above), fixed, improved dQ 128×, not D6;
2. raw central-difference α gradient — replaced with the 1-D's limited face-reconstructed one,
   correct to match production, no effect on D6;
3. causality clip `|ν| ≤ n u^τ` — no effect; reverted to the production default (off);
4. **restricting the domain to the disc `r ≤ rmax`** — this made it *worse* (44.5k → 163k failures),
   and that is what cracked it: a hard vacuum wall is a sharp interface, so the problem could not be
   "the corners" (which the disc removes) and had to be the INTERFACE. `r_domain` remains available
   as a model option, defaulting to `Inf`.

**D7 — CLOSED.** With all sectors at N=300 the shear field grew to `max|π^xy| = 1.0e+03` by τ=4
and `max|u|` reached 4.3 (v = 0.97), while shear ALONE was clean to τ=8. Two independent causes,
both found by measurement:

**(a) A charge-row failure discarded the converged hydro block.** The four residual rows are not
equally robust: rows 2-4 (momentum, momentum, energy) are well conditioned everywhere, row 1
(charge) is nearly degenerate in the dilute tail. Solving them together let the fragile row veto the
three robust ones. Instrumented per-row at N=300:

| failing cells, τ=1.33 | count | share |
|---|---|---|
| **charge row only** (hydro converged) | 2458 | **68.2%** |
| hydro rows only | 0 | 0.0% |
| both | 0 | 0.0% |

Every one of those cells was then reset to vacuum, punching holes into a perfectly good `T` and `u`
field — which is what inflated `max|u|` (1.16 → 3.02 on adding diffusion to shear) and fed the shear
blow-up. Fixed with a **staged fallback** in `primrec2d.jl`: if the coupled solve fails, retry
(yT, uˣ, uʸ) from rows 2-4 with φ frozen, then close row 1 for φ alone by bisection (n is monotone
in φ, so it cannot diverge). Exact for `LatticeHRGEOS`, where `∂P/∂μ = 0` means rows 2-4 do not
contain φ at all; approximate for a general EOS, which is why it is a fallback and not the primary
path.

**(b) The bulk pressure drove the total pressure negative.** With bulk+diffusion, `|Π|/P` reached
**3.50** and `min(P+Π)` went to **-2.7e-4**, making the effective enthalpy and sound speed
meaningless. Added a positivity guard `Π ≥ -0.99 P` — not a tuning knob.

**(c) One more, exposed by (a)'s fix.** The staged fallback initially returned `ok = true` even when
row 1 was *unclosable* (`J^τ - ν^τ ≤ 0`, i.e. the diffusion current exceeds the charge). That kept a
hydro state whose charge contradicted its own conserved variable: total charge drift **1.85e+05** at
N=150, τ=8. Fixed with `enforce_nu_charge_constraint_2d!`, the charge-sector analogue of the S–E
bound: `|ν_⊥| ≤ χ J^τ` guarantees solvability without needing the velocity, since
`|ν^τ| = |u·ν|/u^τ < |ν_⊥|`.

| production IC, all sectors | before | after |
|---|---|---|
| N=300, τ=4: `max|π^xy|` | **1.0e+03** | **3.8e-2** |
| N=300, τ=4: `max|u|` | 4.34 | **1.20** |
| N=300, τ=4: x↔y | 9.4e-13 | **6.6e-13** |
| N=300, τ=8: x↔y | 2.2e-2 | **1.8e-13** |
| N=150, τ=8: primfails | 12740 | **40** |
| N=150, τ=8: charge drift | 1.85e+05 | **2.7e-5** |

**New gate G5** (`test_production_allsectors2d.jl`) runs the production IC with all four sectors to
late time at two resolutions, asserting on exactly the quantities D6 and D7 moved. Nothing in the
previous ladder covered this: every other gate runs either a controlled problem or a single sector,
and both defects needed the real IC, sector interaction AND late time together.

⚠ **Observation, not a defect**: G5 measures `max|π|/P = 0.95`. A shear correction comparable to the
pressure is the edge of applicability for viscous hydro. It is at the dilute edge rather than the
core, but it is worth knowing before quoting anything from the outer region.

### Charge conservation is exact; the outflow number is physics

The `D̃` source is identically zero and the flux divergence telescopes, so any drift in total
`τJ^τ` must be boundary flux. Measured: **9.1e-16 on a closed (periodic) domain**, 1.3e-8 with
outflow boundaries. The latter is real charge leaving the box — the charm background `n(T,α₀)` fills
the whole domain and is not compactly supported — not a scheme error. The gate asserts on the closed
domain and reports both.

---

## 6a. What the first two gates cost — findings

### The shear closure reduces exactly to the 1-D parametrisation

`src/shear_tensor.jl` does NOT store `π^r_r`; despite the docstring, `piR_phys` is the
LOCAL-REST-FRAME diagonal entry, boosted:
`Π^{ττ} = (u^r)² piR`, `Π^{τr} = u^τu^r piR`, `Π^{rr} = (u^τ)² piR`. The 2-D closure written
here reproduces that limit to 2e-16 without being told about it (`test_shear2d_algebra.jl`,
"reduces to the 1-D production parametrisation"), and independently reconstructs `piEta` from
`Πtt - pixx - piyy`. That anchors the 2-D shear sector to the trusted solver rather than to a
fresh derivation only.

### Primitive recovery: two real defects found and fixed

**(1) Row scaling.** The four residual rows differ by ~7 orders of magnitude: with the charm EOS
the charge row is `O(n) ~ 1e-4` while the energy row is `O(e) ~ 1e3`. Against a single global
norm the charge equation is effectively unconstrained — μ carried errors up to **1.4e-8** where
the solve "converged". Residual and Jacobian rows are now equilibrated by per-equation scales.
Measured effect: μ error **1.4e-8 -> 1.8e-13**.

**D3 — does the 1-D production solver share this weakness? MEASURED: mechanism real, magnitude
irrelevant. No published number is affected and no production file was changed.**

Measured on the locus the production IC actually occupies (`data/initial_profiles_physical.csv`:
T ∈ [0.128, 0.563], φ ∈ [-9.84, -4.23]), worst relative charge error over 400 states per point,
guesses perturbed 1% so the seed is not the answer:

| T | φ | E | n | **1-D** dn/n | **2-D** dn/n |
|---|---|---|---|---|---|
| 0.130 | -9.94 | 5.4e-01 | 2.3e-04 | **3.3e-12** | 1.5e-14 |
| 0.200 | -9.10 | 1.1e+01 | 1.1e-03 | 4.7e-13 | 1.4e-14 |
| 0.300 | -6.60 | 7.8e+01 | 2.7e-02 | 3.5e-14 | 1.6e-14 |
| 0.563 | -4.26 | 1.2e+03 | 9.4e-01 | 7.9e-15 | 1.1e-14 |

The 1-D error grows toward the dilute edge exactly as the loose bound predicts — **220× worse than
a row-equilibrated solve at T = 0.13** — while the 2-D version is flat. But 3.3e-12 is ~10 orders of
magnitude below any quoted number. Zero hard failures in all three regimes tested (production seed,
10% stressed seed, cold start).

**Why the 1-D solver is safe, and it is partly luck:** its loop test is `nrm < tol` with
`tol = 1e-15` **absolute**, which is unreachable once `E ~ 1e3`, so the iteration runs on until the
line search stagnates — i.e. to full floating-point convergence. The loose acceptance gate only
defines what it would *accept*, not what it produces. (My first measurement of this was circular —
it seeded the Newton with the exact solution, giving `iters = 0` and proving nothing. The numbers
above use perturbed seeds.)

Recorded permanently as `test/test_primrec2d_vs_1d.jl`, which also checks that the 2-D forward map
reproduces the 1-D conserved variables — measured **8.4e-16**, so the two solvers provably invert
the same problem and the accuracy comparison is meaningful.

**(2) Global convergence.** From a fixed seed (`u = 0`, `T = 0.15`) the Newton STALLED on
**0.95%** of physical-band states — every one of them fast-flow, `|u| ~ 1.5`, failing at
`iters = 0`. The Jacobian at those solutions is well conditioned, so the failure was global, not
local. Fixed with (a) a seed built from the conserved variables by the ideal closed form
`v = M/(E+P)`, `e = (E+P)(1-v²) - P` with `e(T)` inverted by bisection, and (b) a backtracking
line search requiring an actual decrease in the scaled residual. Measured: **0.95% -> 0.00%** over
6000 states, and 0/9000 across the full test matrix.

At 6.4e5 cells a 1% primfail rate is ~6000 bad cells per RHS evaluation, so this had to be closed
before any grid work — it would have been indistinguishable from a physics bug later.

### 6b. The EOS carries charm as a non-back-reacting tracer

`LatticeHRGEOS` returns `e` and `P` **exactly independent of μ** (12.947010000 / 3.2671369339 at
both φ = -5 and φ = 0, T = 0.30). Only `n` responds. Two consequences:
- the `(yT, u^x, u^y)` block DECOUPLES from φ — the Jacobian's φ column is non-zero only in the
  charge row, which is why the block-structure survives pivoting;
- states with `φ ≳ 0` are outside what the EOS models (at φ = 4 the charm rest-mass energy is
  **127×** the total energy density). Production sits at `φ ≈ -4.25` (from
  `data/initial_profiles_physical.csv`, `alpha0 ≈ -1.569`). Gates should sample `φ ∈ [-6, 0]`.

### The production EOS carries charm as a tracer with `dP/dμ = 0` — exactly

Beyond `e` and `P` being μ-independent (§6a), the sharper statement is that
**`LatticeHRGEOS` has `∂P/∂μ = 0` identically while `n ≠ 0`**. Measured over T ∈ {0.15, 0.30, 0.50},
μ ∈ {-1, 0}: `dP/dμ = 0.0000e+00` in every case, against `n` up to 2.6. The Euler relation
`e = T ∂P/∂T + μ ∂P/∂μ - P` holds to **2e-10**, but only because the μ term is zero.

Consequence: `eos_entropy(T,μ,n,e,P) = (e+P-μn)/T` (src/eos.jl:306) subtracts a term the pressure
never contained. **It is not the thermodynamic entropy of this EOS**; the consistent one is
`s = (e+P)/T = ∂P/∂T`. Using the former as a Bjorken invariant puts a dt-INDEPENDENT floor of
**3.0e-4** on gate G0 — which is exactly how the convergence test caught it (order 0.00 instead of
2.00). The G0 reference now uses `s = (e+P)/T`; see the derivation in `test/test_bjorken2d.jl`.

⚠ Note for elsewhere, **not measured and not acted on**: `eos_entropy` feeds `local_thermo`, and
hence `viscosity(T, th, sh) = (η/s)·s`. The spurious `μn/T` term is ~1.4e-4 relative at the
production operating point — far under the η/s uncertainty, so this is a remark, not a defect.
Tracked as **D4**.

## 6f. What is and is not validated — read before quoting anything

The ladder is green, and that is worth exactly as much as the gates cover. Three limits:

**1. The dissipative sectors agree with the 1-D IN THE CORE; the edge is a different story.**
**P6 CLOSED** by gate G7 (`test_dissipative_vs_1d.jl`): both solvers run the production IC with
shear + bulk + diffusion at the Pb+Pb operating point, passed explicitly on both sides. Measured at
N=200, relative L2 of (2-D − 1-D) per radial shell, scaled by the 1-D rms:

| field | global | r<2 | 2-4 | 4-6 | 6-8 |
|---|---|---|---|---|---|
| T | 1.37e-03 | 3.6e-04 | 6.5e-04 | 1.5e-03 | 2.4e-03 |
| α | 1.18e-01 | **5.1e-03** | 7.8e-03 | 5.1e-02 | 2.5e-01 |
| u^r | 2.80e-02 | 5.3e-03 | 6.1e-03 | 1.3e-02 | 2.7e-02 |
| Π | 1.13e-01 | **4.0e-03** | 2.3e-02 | 9.5e-02 | 1.2e-01 |
| π^{rr} | 1.25e-01 | **3.8e-03** | 4.1e-02 | 2.7e-01 | 4.1e-01 |
| π^η_η | 2.93e-02 | **4.8e-03** | 9.2e-03 | 5.7e-02 | 1.3e-01 |
| ν^r | 4.87e-02 | 1.4e-02 | 1.5e-02 | 3.3e-02 | 1.0e-01 |

*(local T in those shells: 0.327, 0.308, 0.259, 0.191; freeze-out is 0.1565)*

**The global L2 is misleading** — it is dominated by the outer shells, where the fields are small,
the profile is steepest, and the 2-D carries guards the 1-D does not have AT ALL: the density-gated
vacuum ramp on the charge sector, the bulk positivity guard, and `E_vac_cut`. Those were not
optional; without them the 2-D solver does not run on this IC (§6d-§6e). A difference there is
therefore expected, and a tight global bound would either fail or force the guards out.

**T agrees to 2.4e-03 even in the 6-8 shell**, so the bulk is sound everywhere — it is specifically
the dissipative fields that degrade outward.

⚠ **CONSEQUENCE FOR USE: do not quote the 2-D dissipative fields from the outer region
(r ≳ 6 fm, T ≲ 0.19 GeV) without further work.** G7 guards the core at ~2× the measured values and
guards T globally.

**2. MOOD is written but not wired.** `mark_bad_2d!` and `expand_bad_2d!` exist in `floors2d.jl` and
are called from nowhere. The solver has floors, the S–E bound, the ν bound, the vacuum cut and the
vacuum ramp — but no first-order fallback for cells whose reconstruction is bad. The 1-D has one.
Tracked as **P7**.

**3. Azimuthal structure is exercised but cannot be verified against anything.** No reference
solution for a deformed IC exists in this repo — that is why the 2-D solver is being built. G6 checks
the four things that ARE decidable: the ε₂=0 control gives identically zero anisotropy, the
anisotropy converges with resolution, reflection in x and y are exact, and conservation holds. It
cannot check correctness.

⚠ **Open observation (P8).** On a DEFORMED IC at N=300, reflection symmetry degrades to ~1.8e-3,
while it is at round-off for the same deformation at N=200 and for ε₂=0 at N=300:

| | refl_x | refl_y |
|---|---|---|
| ε₂=0, N=300 | 3.1e-13 | 3.5e-13 |
| ε₂=0.10, N=300 | 1.2e-03 | 1.2e-03 |
| ε₂=0.25, N=300 | 1.8e-03 | 3.4e-13 |
| ε₂=0.25, N=200 | 1.5e-10 | 1.8e-10 |

So it needs deformation AND high resolution together. The bulk observable is unaffected — the
anisotropy converges to 0.08% across N=100→300 — so this is likely a small number of cells, but it
is a max-norm over cells and has not been localised. G6 therefore gates at N ≤ 200.

## 6g. F1 — the un-averaged IC, and the rest of the queue

**F1 CLOSED.** `Julia/Projects/ALICE_IC_Creation/MCGCollisionDensity2D.jl` +
`BuildIC2D.jl` keep the binary-collision midpoint VECTORS that
`MCGCollisionDensity.jl` reduces to radii before depositing `azimuthal_gauss`. That
one φ-average was where the azimuthal information died — upstream of every solver.

| Pb+Pb 0-5%, 8000 min-bias, 400 selected | value |
|---|---|
| `∫ n_coll dx dy` vs `⟨N_coll⟩` | **-0.000%** (self-normalising, as in 1-D) |
| N_charm (pairs) vs the 1-D build | **24.09 vs 24.04 — ratio 1.0023** |
| T_max vs the 1-D central temperature | **0.5814 vs 0.5814** |
| ε₂ (participant-plane aligned) | **0.1054** |
| ε₂ (`align_pp = false` control) | **0.0165** ≈ 0 |

The control matters: averaging a centrality class WITHOUT rotating each event into
its own participant plane washes the deformation straight back out. That it returns
ε₂ ≈ 0 and reproduces the 1-D radial profile is what shows the deformation is real
and not an artefact of the 2-D deposit.

⚠ **The normalisation is INHERITED, not re-derived.** `TemperatureCalibration.jl`
fixes T(r,τ₀) by MCG → Fluidum → Cooper-Frye tuned to ALICE N_π; redoing that in
2-D needs a 2-D freeze-out surface, which does not exist (**P9**). `BuildIC2D.jl`
instead uses the calibrated radial pair as a density → T map applied pointwise. It
reproduces the 1-D charm count to 0.2% and the central temperature exactly, but
**the pion yield of a 2-D run built this way has not been checked against ALICE.**

🔑 A factor-2 bug was caught here by the N_charm cross-check: the first version
hardcoded σ_NN and dσ/dy in **mb** where the pipeline works in **fm²**, and dropped
the 0.8 shadowing. Both are now READ from `metadata_DensityHard.txt`, so they
cannot drift from the 1-D build.

### First 2-D physics run (gate G8)

| | ε₂(IC) | momentum anisotropy | response |
|---|---|---|---|
| τ=2 | 0.0903 | +0.0260 | 0.288 |
| τ=4 | 0.0903 | +0.0345 | 0.383 |
| τ=8 | 0.0903 | +0.0559 | 0.619 |
| τ=8, N=250 | 0.0903 | +0.0552 | 0.612 |

Spatial eccentricity converting to momentum anisotropy, building with time — the
defining hydrodynamic response, resolution-stable to 1.2%.

### The rest of the queue

- **P7 CLOSED**: MOOD wired (`force_first_order` threaded through `rhs_2d!` →
  `_faces_2d!`; `_stage_2d!` escalates mark → expand → retry before halving dt).
  Cut primfails on the elliptic IC 200 → 108 at N=150.
- **P8 CLOSED**: the deformed-IC reflection residual is **entirely below
  freeze-out in the box corners**. At N=300, ε₂=0.25: globally 1.8e-3, but
  **above T_fo it is 5.3e-15**. Every contributing cell is at r ∈ [18.6, 24.7],
  T ∈ [0.067, 0.116]. G6 now asserts on the observable-producing region and
  reports both.
- **D5 CLOSED, negligible.** Measured on a real 1-D run: the error from the
  `Dy` form is **5.9e-5** relative to the ν-update denominator, and the whole
  `τ_n v Dy` term is only **4.8e-4** — both swamped by the backward-Euler weight
  `A ≈ 80`. Real algebra, no production change warranted.
- **D4 CLOSED, negligible where used.** The `eos_entropy` `-μn/T` term costs
  **3.5e-3** on η along the production locus (my earlier estimate of 1.4e-4 was
  25× too small — measured, not guessed). It reaches 17% only at high T AND high
  charm fugacity, which production does not visit. η/s uncertainty is O(50%).

## 6h. The un-averaged IC, second pass — and a measured trade-off

**T and the charm density now carry DIFFERENT geometries.** The first version of
`BuildIC2D.jl` derived T from the collision density, which slaved the two profiles
together. But hard processes scale with BINARY COLLISIONS and the soft entropy that
sets T scales with PARTICIPANTS, and the 1-D pipeline already keeps them distinct
(`nhard_profile.txt` from N_coll, `T_profile.txt` from MCG's entropy background).
`mcg_fields_grid` now returns both fields from the same events with the same
per-event Ψ₂ rotation:

| Pb+Pb 0-5%, 8000 min-bias | value |
|---|---|
| ε₂, binary-collision field | **0.1054** |
| ε₂, entropy/participant field | **0.0784** |
| N_charm vs the 1-D build | 24.09 vs 24.04 (**ratio 1.0023**) |
| T_max vs the 1-D central T | 0.5814 vs 0.5814 |

α then follows from BOTH: writing `n = A(T)·exp(φ)`, the 1-D triple
(T, alpha, n_hard) tabulates `A(T)` — verified, `n_EOS(T, α·T)` matches
`nhard_profile.txt` to ~1% through the fireball — and
`φ(x,y) = ln(n_hard(x,y)/A(T(x,y)))`.

🔑 **Two bugs caught by cross-checks, neither visible in the fields themselves:**
1. σ_NN and dσ/dy hardcoded in **mb** where the pipeline works in **fm²**, plus the
   0.8 shadowing dropped: N_charm 7.8× wrong. Now read from
   `metadata_DensityHard.txt`, with a **hard assert** at 5%.
2. `azimuthal_average` returned **0.0** for empty bins. Averaging onto the 1-D
   radial grid (dr=0.1) from a 2-D grid with dx=0.25 leaves most bins empty, so the
   density → T map was built from a comb of zeros. Empty bins are now NaN and
   interpolated, and the average is taken on a radius grid matched to the 2-D
   spacing.

### The charge-loss / stability trade-off (gate G8)

Charge drift on the un-averaged IC grows with resolution and time: **4.7e-6** at
N=150 but **3.3e-3** at N=250, τ=8. The mechanism is the cold edge — the vacuum cut
and the density-gated ramp both delete charge there. Loosening them fixes it, and
breaks the charge sector:

| N=250, τ=8 | dQ | x↔y (elliptic IC) |
|---|---|---|
| `T_vac_cut`=0.05, `n_lo`=1e-6 (default) | 3.3e-3 | **4.5e-13** |
| 0.02, 1e-9 | **2.1e-6** | **1.00** ← D6 returns |

So the loss is the PRICE of a stable charge sector, not a defect to be tuned away.
G8 asserts tightly at N=150 (1e-4) and loosely at N=250 (2e-2) with this recorded
next to the assertion, so nobody "fixes" it by loosening the thresholds.

### P10 CLOSED — the fluid-vacuum face was a REFLECTING WALL

The T slices showed spikes at r ≈ ±10 fm at late times, above freeze-out. Cause, from
dumping the cells across the interface at τ=8:

| x [fm] | T | E |
|---|---|---|
| 9.20 | 0.1760 | 1.43e+00 |
| **9.36** | **0.2671** | **1.84e+01** |
| 9.52 | 0.0000 | 1.00e-20 (vacuum) |

**20× the neighbour's energy, in one cell.** In `_faces_2d!`, a face whose neighbour is
vacuum failed `prim_to_cons_2d!` (`eos_Pne` underflows to `e = 0` at `T_MIN`) and the code
did `continue`, **leaving the face flux at zero**. A zero flux at a fluid/vacuum face is a
perfectly reflecting wall: the fireball pours energy into its outermost cell and none can
leave. It had been there since P1c and affected every run.

Fix: give the vacuum side an explicit FLOOR state (`_floor_prim_2d!`) so HLLE runs
normally — it then supplies its own upwinding and dissipation, and the vacuum side
contributes nothing. Afterwards the profile is monotone straight through:

| x [fm] | T | E |
|---|---|---|
| 9.20 | 0.1588 | 8.71e-01 |
| 9.36 | 0.1576 | 8.31e-01 |
| 9.52 | 0.1564 | 7.92e-01 |

🔑 The first attempt — substituting the fluid side's own flux, restricted to outflow —
made it far WORSE (E reached 4e17). A one-sided flux carries no dissipation, and across a
13-order jump that is unconditionally unstable. The lesson is to let the Riemann solver
see a valid state on both sides rather than hand-rolling the flux.

**The wall was doing far more damage than the spikes, and it SUBSUMES P8.** It had been
present since P1c, in every 2-D run:

| | with the wall | fixed |
|---|---|---|
| E in the outermost fluid cell, τ=8 | 18.4 | **0.83** |
| T half-width at τ=8 [fm] | 9.52 | **12.56** |
| charge drift, N=250, τ=8 (G8) | 3.3e-03 | **6.8e-06** |
| reflection symmetry, deformed IC, N=300 (G6) | 1.8e-03 | **2.7e-13** |
| primfails, N=300 elliptic (G6) | 1432 | **436** |

So the fireball was being **artificially confined** — late-time expansion and the
freeze-out surface were both wrong — and two effects I had written off as unavoidable
were this one bug:
- the **P8** reflection residual, which I had characterised as a benign sub-freeze-out
  corner effect. It was the wall. **P8 is therefore closed by this fix, not by the
  earlier reasoning**, and G6's global reflection figure is now 2.7e-13.
- most of the **edge charge loss** I had presented as the price of the vacuum ramp
  (§6h). The trade-off is real but far smaller than measured: 6.8e-6, not 3.3e-3.

⚠ Also corrected: I flagged `max|π|/P = 0.95` as "the edge of applicability". Measured
ABOVE FREEZE-OUT, where observables come from, it is **0.202** (N=150, τ=8) and **0.340**
(N=300, τ=4) — a healthy 20-34%. The 0.95 was entirely dilute tail. G5 now asserts on the
freeze-out-restricted value and reports the global one, as G6 does for reflection.

---

## 7. Status

| id | item | state |
|---|---|---|
| P0 | derivation: geometry, conservative form, shear closure, charge closure | **done** — §1-3 |
| P1a | `grid2d.jl`, `state_layout2d.jl`, `shear2d.jl` | **done**, gated: `test_shear2d_algebra.jl` 2010/2010 at round-off |
| P1b | `primitives2d.jl`, `primrec2d.jl` (4-unknown Newton + seed + line search) | **done**, gated: `test_primrec2d.jl` 33/33, 0/9000 recovery failures; `test_primrec2d_vs_1d.jl` 49/49 |
| P1c | `fluxes2d.jl`, `reconstruction2d.jl`, `bc2d.jl`, `work2d.jl`, `rhs2d.jl`, `timestepper2d.jl`, `main2D.jl` | **done**, gated: `test_bjorken2d.jl` 9/9 |
| P2 | `dissipation2d.jl` — shear + bulk NS targets, IS relaxation, projected comoving derivative | **done**, gated: `test_dissipation2d.jl` |
| P3 | `transport2d.jl` + charge block — `(α, ν^x, ν^y)`, closes **D2** | **done**, gated: `test_charge2d.jl` |
| **G0** | Bjorken: `τJ^τ` drift **0.0**, `u^x=u^y` **0.0**, transverse spread **0.0**, n err 4.4e-16, SSPRK2 order **2.00**, SSPRK3 order **2.99** | **PASS** |
| **G2** | shear/bulk: NS traceless 2.4e-15; `π_NS^{yy}` vs 1-D **0.0 exactly**; viscous Bjorken vs independent ODE e 9.7e-5, π 2.1e-3; viscous 13.8% hotter than ideal with `π^η_η<0`; splitting order 1.05 | **PASS** |
| **G4** | **reproduction**: 2-D from the production IC vs the 1-D production run — T agrees **L2 6.4e-4 / Linf 2.7e-3** at dx=0.2, converging at order **0.88** in dx; azimuthal spread 2.4e-3 and falling; x↔y **3.5e-14** | **PASS** |
| **P10** | fluid-vacuum face flux left at ZERO = a reflecting wall | **CLOSED**, and it subsumes P8 |
| **G5** | **production IC, all four sectors, late time**: N=150/τ=8 primfail **40**, x↔y **5.0e-12**; N=300/τ=4 x↔y **6.6e-13**, `max\|u\|` 1.20, min(P+Π) > 0, dQ 9.3e-6 | **PASS** |
| **G7** | **dissipative sectors vs the 1-D on the production IC**, all sectors both sides: core (r<4) α 7.8e-3, Π 2.3e-2, π^{rr} 4.1e-2, π^η_η 9.2e-3, ν^r 1.5e-2; T **1.4e-3 globally** | **PASS** |
| **G8** | **un-averaged production IC** (F1's product): ε₂(IC) 0.090 → momentum anisotropy **+0.056** at τ=8, building with time, resolution-stable to 1.2% | **PASS** |
| **G6** | **non-axisymmetric IC** (production profile on an elliptical radius): ε₂=0 control anisotropy **identically 0**, anisotropy **converges to 0.08%** over N=100→300, reflection symmetry 1.5e-10 at N≤200 | **PASS** |
| **INT** | integration, all 11 fields on an ELLIPTIC (ε₂≠0) IC — the case 1-D cannot represent: runs to τ=6, primfail **0**, `π^xy` ≠ 0, momentum anisotropy **+0.186** | **PASS** |
| **G3** | charge: τ_n copies **bit-identical**; `ν_NS` vs 1-D 6.2e-16; **closed-domain charge drift 9.1e-16**; 0/2104 cells up-gradient; x↔y asymmetry **0.0 exactly** | **PASS** |
| **Gk** | **charge DISPERSION** (§6aa): IS root reproduced to **0.02%** at k/k_*=0.48; the branch collision **bracketed** in (0.524, 1.047) against a predicted `k_*`=0.542; on the propagating branch k×6 moves the damping ×1.8 where diffusive gives ×36; control `τ_n`→0 recovers Fick to 3.27% | **PASS** (39/40 + 1 `@test_broken` = D8) |
| **D8** | 🔴🔴 `τ_n` in the charge sector is short by **exactly `g_hq` = 6** — `src/dissipation.jl` and `src2d/transport2d.jl` lacked the `eos.g_hq *` that `main2.jl:233` carries; the SAME bug the README records as fixed in two other modules in 2026-07. Signal speed superluminal above **T = 0.4924 GeV** (production IC peaks at 0.5814). Measured blast radius: T 1.9e-7, u 8.2e-7, but charge density **13.6%** and current **135%** | **CLOSED 2026-09-02** (RS instruction) — `eos.g_hq *` added in both files together; τ_n now matches the closed form to **2.2e-16** and the signal speed is **subluminal everywhere** (0.285–0.423c). G3a still bit-identical. ✅ **Blast radius CLOSED**: every live consumer of the fixed path exports/uses **T and u^r only** — LP1's and O+O's `generate_physical_background_fivo.jl` `jldsave` exactly `T_grid, ur_grid` + splines, and `TemperatureCalibration.jl:92` states "alpha0/nu_r0 do not drive the bulk". The papers' charm currents come from `main2IS2.jl`, already bare since 2026-07. ⭐ Independent confirmation: `FiVoFluidumComparison/BARE_TAUN_REGEN.md` verified `τ_n(T_fo) = 1.8088 fm = 15.55·D_sT` and the fixed code reproduces it exactly. **No published charm current moves.** See §6aa; the cost is **D9** |
| **D9** | 🔴 the D8 fix **breaks the 2-D charge sector**: ladder 13/18 (G5/G6/G7/G8/G9), G5's x↔y **6.6e-13 → 1.44e-01** at N=300 = D6 returning. Cause MEASURED: `max\|ν\|/n` above T_fo **0.21 → 1.17**, so the charge row goes degenerate — the vacuum ramp / staged fallback / admissibility bound were all calibrated when `τ_n` was 6× too short. ⚠ the 1-D suite PASSES with the fix, so this is `src2d/` only | **FIXED 2026-09-02** — `τ_eff = wv·τ_n`: ramp the relaxation TIME by the weight that already ramps the drive. G5 at N=300: primfail **12292 → 0**, max\|u\| and max\|π\|/P back to baseline exactly. ⚠ NOT inert (wv reaches 0.22 above T_fo) but it moves the RATE, not the fixed point. See §6ab |
| P2 | shear + bulk sector, NS targets, IS relaxation, constraint projection | not started |
| P3 | charge sector `(α, ν^x, ν^y)`, incl. the D2 covariant-drive derivation | not started |
| P4 | G4 reproduction gate on the production IC | **done** — `test_reproduction2d.jl`; runs BOTH solvers in-process from the 1-D's own `load_initial_interpolants`, so an IC mismatch is impossible |
| P5 | robustness: floors, S–E bound, ν admissibility bound, vacuum cut, vacuum ramp, staged recovery, bulk positivity | **done** — all four sectors run the production IC to τ=8 at N=150 and N=300 with x↔y ≤ 5e-12; gated by G5 | — full 11-field elliptic IC runs clean: `ok`, **primfail 0**, shear constraint 0.0, 148 steps / 3.8 s on 96². No MOOD, floors or vacuum ramps yet; those are the remaining P5 work |
| F1 | un-averaged 2-D IC | **CLOSED** — `MCGCollisionDensity2D.jl` + `BuildIC2D.jl`, ε₂=0.105, N_charm within 0.2% of the 1-D; see §6g |
| D2 | derive the 2-D covariant NS drive `∇^⟨i⟩α`; gate it | **CLOSED** — `ν_NS^i = -κ(∂_iα + u^i Dα)`; setting `u^y=0` gives `-κ[(u^τ)²∂_rα + u^ru^τ∂_τα]`, the production expression exactly (6.2e-16, `test_charge2d.jl` G3b) |
| D5 | 1-D `Dy` carries a spurious `1/u^τ` on its `∂_τ` piece | **CLOSED, negligible** — 5.9e-5 relative to the ν-update denominator; production untouched; see §6g |
| **D6** | charge sector unstable on the production IC — degenerate charge row at the fluid-vacuum interface | **CLOSED** by the density-gated vacuum ramp (x↔y 1.00 → 1.3e-13); see §6e |
| **D7** | with ALL sectors at N=300, `\|π^xy\|` grew to 1e3 by τ=4 | **CLOSED** — a charge-row failure was discarding the converged hydro block (68.2% of failures), plus a negative total pressure; see §6e |
| P6 | compare the DISSIPATIVE sectors against the 1-D solver on the production IC | **CLOSED** by gate G7 — core agreement sub-percent to a few percent, edge degrades to tens of percent where the 2-D carries guards the 1-D lacks; see §6f |
| P7 | wire MOOD | **CLOSED** — see §6g |
| P8 | reflection symmetry on a deformed IC at N=300 | **CLOSED** — entirely below freeze-out in the box corners; above T_fo it is 5.3e-15; see §6g |
| P10 | T spikes at the fluid-vacuum interface | **CLOSED** — the face flux was left at ZERO there, i.e. a reflecting wall; 20x energy pile-up in one cell. Fixed with a floor state so HLLE runs. See §6h |
| P9 | re-derive the ALICE N_π calibration in 2-D (needs a 2-D freeze-out surface) — until then `BuildIC2D.jl`'s normalisation is inherited | **open** |
| D4 | `eos_entropy`'s `-μn/T` term is not thermodynamic for `LatticeHRGEOS` | **CLOSED, negligible** — 3.5e-3 on η at the production locus (not 1.4e-4 as estimated); see §6g |
| D3 | measure whether the 1-D production primrec shares the row-scaling weakness | **CLOSED, negative** — see §6a. Mechanism real (220× at the dilute edge), magnitude 3.3e-12, no manuscript affected, production untouched |
| D10 | eight `IdealDiffVisc2DModel` knobs (`diffusion_drive`, `deltaPi_factor`, `taupi_pi_factor`, `lambda_Pi_pi/pi_Pi_factor`, `{shear,bulk,diff}_dt_coeff`) were declared for 1-D parity but read by NOTHING in `src2d/` — the 1-D solver honours all eight, so a 1-D↔2-D A/B at non-default settings silently compared different physics | **GUARDED 2026-09-04** — `reject_unwired_knobs_2d` (primitives2d.jl) refuses any non-default value, called from `build_model_2d` AND `run_sim_2d!`; every existing caller passes defaults (verified by grep + the guard's own 6-case test). Nothing shipped affected: the knobs default inert. Wire-and-gate before lifting the refusal |
| D11 | `step_ssprk2_2d!` sanitises stage 1 at `τ` while the stage state is at `τ+Δ` (SSPRK3 uses `τ+Δ`); only the ν-cap `J^τ = U[iDtau]/τ` reads the time, so the cap is loose by ≤ CFLτ = 5 % | **CLOSED 2026-09-08** — `_stage_2d!` now takes `τ_state` beside `τ`; the RHS still evaluates at `τ`, the sanitiser and the admissibility test use `τ+Δ`. Closed as part of D12, which needs the right `τ` because it inverts the state |
| **D12** | 🔴 the MOOD escalation and the dt-halving retry were **UNREACHABLE**. `state_ok_2d` tested exactly the invariants `sanitize_stage_2d!` imposes one line earlier (finite, `E ≥ Emin`, `D ≥ 0`), so it could not fail; `mark_bad_2d!`, `expand_bad_2d!` and `force_first_order` were dead code. MEASURED: 2000 deliberately pathological states through `sanitize_stage_2d!` → `state_ok_2d` true **2000/2000**, while `mark_bad_2d!` would have flagged cells in all 2000. Its bound was independently too loose (`χ(E+\|E\|) = 2χE` against a physical `\|S\| ≤ E+P`): states with `1.0 ≤ \|S\|/E < 2.0` are not invertible by `cons_to_prim_2d!` and it flagged none of them | **CLOSED 2026-09-08** — `cell_admissible_2d` (floors2d.jl) is now the single predicate behind both `state_ok_2d` and `mark_bad_2d!`, mirroring `src/mood.jl:admissible_state_fast`: finiteness → near-vacuum escape → `\|v\| < 1` → `\|S\| ≤ SR_MARGIN_2D·χ(E+P+\|Π\|+Σ\|π\|)` → **run the recovery**. `SR_MARGIN_2D = 0.98 < 1` is what makes it non-vacuous: `enforce_S_energy_constraint_2d!` rescales to exactly `χ(E+Peff)`, so a test at `χ` would again be satisfied by construction. Re-measured: 0/2000 admissible, and the predicate now tracks recoverability exactly (`\|S\|/E = 0.5` ok, 1.0–2.5 flagged). ⚠ It is reachable but does NOT fire on any ladder IC — 0 stages rejected over 316 steps of the G9 single-event run. Chasing that is what found **D15**, and D15 is the answer: no stage was ever inadmissible, the recovery was merely giving up on states it could invert. This is very likely what main2D.jl's own note was seeing — a single-event IC running to completion with `\|π\|/P = 1e12` and `max\|u\| = 58`. Ladder re-run after the fix |
| **D13** | 🔴 `_diff_tauN_impl`'s generic-EOS `z > 50` branch was **dimensionally wrong**: it returned `(D_sT/48)·m²/T²`, which is dimensionless, where `τ_n` is a GeV⁻¹. MEASURED across the branch point: `τ_n` fell **40.03 fm → 1.20 fm**, a 33× discontinuity at `z = 50`. Present in `src/dissipation.jl` AND its verbatim 2-D copy `src2d/transport2d.jl` — the same "the gate checks a copy of itself" shape as D8 | **CLOSED 2026-09-08** — replaced by the cancellation-free closed form `τ_n = D_sT·z·K₃/K₂/T`, which is what the branch below reduces to identically (`2K₁-3K₃+K₅ = 48K₃/z²`, exact from the K-recurrence). Continuous and exact across the join now (ratio 1.00000 at z = 49 … 200). **Nothing shipped was affected**: `z > 50` means `T < m/50 = 0.030` GeV, below `T_vac_cut = 0.05` and far below freeze-out, so no production cell ever reached it |
| **D14** | 🟠 `run_sim_2d!` was **not restart-neutral**: it NaN'd `ux_prev`/`uy_prev`/`alpha_prev` on entry, so the first relaxation substep of every call dropped the `∂_τ` pieces of the covariant NS drives. MEASURED on a τ = 0.4 → 3.0 elliptic run, cells above `T_fo`, per restart step: `σ^{ij}` median 0.5 % / p90 1.9 % / max 3.1 %; `Dα` median 2 % / p90 10 % (`θ` only 0.2 %, its `∂_τ` piece being `u^i∂_τu^i/u^τ`). Harmless when a chunk is many steps — but `freezeout2d.jl` chunks at `dτ = 0.02` against a CFL step of the same size, about one step per call, so the **whole freeze-out evolution ran with those terms off** | **CLOSED 2026-09-08** — the history now belongs to the WORK ARRAY: `Work2D` seeds `x0_*` and the three `*_prev` with NaN (not 0.0, which `kinematics_2d` would read as a real previous step and difference against `u = 0`), and `run_sim_2d!` gained `reset_history::Bool = (work === nothing)` — reset when it allocated the work itself, keep it when the caller hands one in. No call-site change was needed: every existing caller allocates its `wk` immediately before its own evolution and reuses it for nothing else (grep, 2026-09-08). Pass `reset_history = true` to reuse a work array across UNRELATED runs |
| **D15** | 🔴🔴 `_primitive_pass!`'s recovery failures were a **WARM-START ARTIFACT**, and every one of them **blanked a cell of real matter to cold vacuum** (`T = T_MIN`, `u = 0`, `n = 0`) — a hole in `work.yT/ux/uy` that MUSCL then reconstructs the neighbours' faces through. Found by chasing D12's caveat (why does a reachable MOOD never fire?). MEASURED on the G9 single-event IC, N=200, 316 steps to τ=8: of the cells the pass could not recover, 9 429 560 were near-vacuum and EXPECTED, and **8 625 held real matter (27.3/step). Re-running `cons_to_prim_2d!` on exactly the same conserved state with a FRESH seed inverted 100.0 % of them — 0 genuinely non-invertible.** That 8 625 is exactly the `pf = 8625` gate G9 reported, so its entire "primfail" population was this, not bad states | **CLOSED 2026-09-08** — `cons_to_prim_2d!` is now a wrapper that retries once from `seed_from_conserved_2d` when a warm start fails (`_cons_to_prim_attempt_2d!` is the single solve). The fresh seed is a genuinely different basin — it inverts the IDEAL relations in closed form — not a second pass at the same one. No retry after `PRR_VACUUM`, or when there was no warm start. Re-measured: **8625 → 0**. Cost is nil: it runs only after a failure. Isolated re-timing of the G9 run is 15.6 s at N=200 and 42.3 s at N=300 against a 15.4/40.2 s pre-audit baseline (+1 %/+5 %; a 47 % figure in one ladder run was contention from a concurrent session, not this). On the converged final state the retry is needed by **0** of 39 525 non-vacuum cells — once the solution is clean the warm starts stop going stale. Ladder after D12+D15: 18/18 and **`primfail = 0` on every gate** (G6 336/132/544→0, G8 13/224/146→0, G9 8625→0), with G9's shear-regulator inertness improving 6–100× (dv2/v2 0.0028→0.0005, d|π|/|π| 0.0097→0.0001) |
| **D16** | 🟠 `project_shear_traceless_2d`'s docstring claimed the projection "cannot amplify" because `π^{ττ}_orth` is convex-weighted. FALSE — the weights do not sum to 1 (the cross term is counted twice) and `Σ\|w\| = (\|u^x\|+\|u^y\|)²/(u^τ)²` crosses 1 at `u^x = u^y = 1/√2` (\|v\| ≈ 0.707) and tends to 2. MEASURED `\|π^{ττ}\|/max\|π^{ij}\|` = 0.086 at u=(0.2,0.1), 1.33 at (1,1), 1.96 at (5,5) | **CORRECTED 2026-09-08, documentation only** — the sharp statement is `\|π^{ττ}_orth\| ≤ 2 max\|π^{ij}\|`: bounded, not non-amplifying. The reason to correct `pieta` rather than eliminate `π^{xx}` is UNAFFECTED — it is the x↔y symmetry argument, which stands on its own |
| **D17** | 🟡 the IS relaxation denominators were floored at `1e-12` (`max(A + 1 + δθ, 1e-12)`, shear and charge), turning a near-singular denominator into a ~1e12 amplification with nothing reporting it | **CLOSED 2026-09-08** — floored at `0.5(A+1)` instead, which bounds the second-order term's effect at a factor 2. INERT in production: the floor bites only when `(4/3)\|θ\|Δ/u^τ > 1`, i.e. `\|θ\| > 0.75 u^τ/Δ ≈ 31 fm⁻¹` at production resolution, against `\|θ\| ~ few fm⁻¹`; the ladder is unchanged by it |
| **D18** | 🟡 `test_gubser_viscous2d.jl` header quoted `pibar_NS = -(4/3)(η/s)tanh(ρ)/T̂` | **CORRECTED 2026-09-08, documentation only** — the sign is `+`: the ODE's own fixed point `-π̄/τ̂_π + (4/15)tanh ρ = 0` gives it, as do `solve_ode`'s seed (L99) and the assertion (L205). Only that one line carried the minus; L62 already had it right |

### Cost — MEASURED (`bench2d.jl`), and my early estimate was too pessimistic

At the top of this document I guessed that 2-D would take runtime "from minutes to hours".
Measured on 24 threads, production IC, all four sectors:

| N | cells | steps (τ 0.4→4) | wall | ns / cell-step |
|---|---|---|---|---|
| 100 | 10 000 | 63 | 3.0 s | 4740 |
| 150 | 22 500 | 83 | 3.4 s | 1792 |
| 200 | 40 000 | 105 | 7.0 s | 1668 |
| 300 | 90 000 | 152 | 20.7 s | 1513 |

Per-cell cost *improves* 3.1× from N=100 to N=300 — thread utilisation, not algorithmics;
the small grids simply cannot fill 24 threads. Total cost still scales ~N³ (cells ×N², steps
×N through the CFL).

Projection: **N=400 (dx=0.10 fm) to τ=13 is ~3 minutes; N=800 (dx=0.05 fm) ~26 minutes.**
Matching the 1-D grid spacing exactly (dr=0.025 ⇒ N=1600) would be ~3.5 hours. So the
original "hours" estimate was right only for the very finest grid, and wrong by ~2 orders
of magnitude for the resolutions actually used.

⚠ **The per-sector cost split is NOT resolved.** Single-rep wall times were
6.22 / 7.75 / 7.41 / 6.55 / 6.91 s for ideal / +shear / +bulk / +diffusion / all-three —
and "all three" (+10.0% over ideal) came in *below* "shear alone" (+22.2%), which is
impossible. The spread is run-to-run noise. Attributing cost per sector needs repetitions
that this benchmark does not do.

---

## 6i. Centrality classes — a much more anisotropic IC, and a map that would have hidden it

`BuildIC2D.jl all` now builds three classes in one pass (0–5%, 20–30%, 30–40%). The point is
the deformation: the 0–5% entropy field carries ε₂ = 0.079, which is a barely-visible almond.

| class | ⟨N_coll⟩ | ε₂ (collision) | ε₂ (entropy) | N_charm | T_max [GeV] |
|---|---|---|---|---|---|
| 0–5%   | 1786.98 | 0.1072 | **0.0794** | 23.79 | 0.5814 |
| 20–30% |  574.52 | 0.3054 | **0.3283** |  7.65 | 0.5346 |
| 30–40% |  321.96 | 0.3655 | **0.4011** |  4.29 | 0.5109 |

### 🔴 The density → T map has to be calibrated on ONE class, and it was not

`T_of_s = monotone_map(s_avg, T_1D(rmap))` is *self-calibrating*: it matches the φ-average of
this file's own 2-D entropy field to the 1-D calibrated `T_profile.txt`. That is exactly right
for 0–5%, the class the 1-D pipeline was calibrated on — and it is a trap for every other class.
Rebuilding the map per class matches **each** class's own φ-average to the **same** 1-D profile,
so a peripheral collision is handed the central temperature by construction: T_max identical for
every centrality, the whole centrality dependence of T erased, and only the *shape* anisotropy
surviving.

The guard that was supposed to catch this (`T_max ≤ T_max(0–5%)·1.01`) would have **passed**,
because it would have been comparing the profile to itself. The same shape as the CharmTempLib
trap: *a gate that reuses the quantity under test can never fail.*

Fixed by `reference_s_avg` — the map is built once on 0–5%, cached in `ic2d_ref_smap.txt` under a
key covering seed / n_minbias / dx / xmax / align_pp / W / √s, and applied unchanged to every
other class. The monotone T_max ladder 0.5814 → 0.5346 → 0.5109 above is what says it works;
before the fix all three read 0.5814.

### The normalisation invariant is centrality-independent, and τ₀ cancels

`N_charm = (∫n_coll dx dy)·(dσ/dy)/(σ_NN·τ₀)·τ₀ = N_coll·(dσ/dy)/σ_NN`. Comparing the absolute
`N_charm` to the 0–5% value only works for 0–5% (it falls to 0.32× and 0.18× of it); the class-
independent statement is the ratio, and it holds at 0.013314 for all three to 6 digits. The first
version of the guard divided by τ₀ as well and failed by exactly 1/τ₀ = 2.5.

### The hydrodynamic response, measured

Half-width at half the central value, `y/x` (out-of-plane / in-plane), 30–40%:

| τ [fm/c] | 0.4 | 1.0 | 2.0 | 4.0 | 6.0 | 8.0 |
|---|---|---|---|---|---|---|
| T  y/x | 1.490 | 1.471 | 1.393 | 1.304 | 1.194 | **1.160** |
| n  y/x | 1.640 | 1.640 | 1.519 | 1.242 | 0.962 | **0.904** |

The almond rounds out monotonically, and the *charm* distribution crosses 1 and inverts by τ ≈ 6 —
the in-plane pressure gradient is the steeper one, so the fluid pushes further in x than in y and
drags the tracer with it. On 0–5% the same numbers barely move (T y/x 1.047 → 1.039). That is the
whole reason to run a peripheral class.

### |ν|/n crosses 1 — and every one of those cells is below freeze-out

The global maximum of |ν|/n (over cells with n > 1e-6 fm⁻³) reaches **1.25** at τ = 1 on 20–30%,
which would be outside the domain of a first-order current. It is not: measured, every one of
those maxima sits at n ≈ 2e-6 fm⁻³ and T ≈ 0.09–0.12 GeV — five decades below the peak density
and **below T_fo = 0.1565**, i.e. in the dilute tail that produces no observables.

| class | max |ν|/n, global | max |ν|/n, above T_fo |
|---|---|---|
| 0–5%   | 0.97 (τ=2) | **0.211** (τ=1) → 0.036 (τ=8) |
| 20–30% | 1.25 (τ=1) | **0.250** (τ=1) → 0.023 (τ=8) |
| 30–40% | 1.10 (τ=2) | **0.275** (τ=1) → 0.011 (τ=8) |

`plot2d_evolution.jl` now prints both, for the same reason G5 gates `max|π|/P` above freeze-out
and only reports the global figure: an applicability statement belongs where the observables are.

### The late-time central dip is physical, not a grid artefact

At τ = 8 the 30–40% freeze-out contour splits into two lobes on the x-axis: T(0) has fallen just
below an off-centre maximum. Resolution test, to τ = 8 on the same IC:

| N | dx [fm] | T(0) | max_x T | at x | dip |
|---|---|---|---|---|---|
| 150 | 0.213 | 0.15524 | 0.15739 | −4.16 | 1.37% |
| 200 | 0.160 | 0.15523 | 0.15742 | −4.24 | 1.39% |
| 300 | 0.107 | 0.15521 | 0.15744 | −4.21 | **1.41%** |

Converged in both depth and position — the late-time flattening/hollowing of a strongly flowing
fireball (max|u| ≈ 3), not the scheme. The lobes sitting at x < 0 rather than symmetrically is the
residual event-by-event asymmetry of an un-averaged IC, which is not mirror-symmetric.

### Gate status after the rebuild

`ic2d_00-05.csv` was regenerated by this pass (⟨N_coll⟩ 1809.59 → 1786.98), so the whole ladder was
re-run against it: **11/11 pass**, G8 charge drift 2.8e-6 / 1.0e-6 / 6.8e-6, anisotropy response
resolution-stable to 1.40%.

---

## 6j. Initial-state fluctuations — G9, the shear regulator, and a reproducibility defect

Two different things are called "fluctuations" here. **There is no thermal/hydrodynamic
fluctuation sector**: `grep -rn randn src/ src2d/` returns nothing, in either solver. This
section is about the other one — **initial-state** fluctuations, which the pipeline was
silently averaging away.

### The ensemble IC has no ε₃, by construction

`mcg_fields_grid` rotates each event into its own participant plane and then adds it. That
preserves ε₂ exactly — it is why the ensemble almond survives — and destroys everything else.
Measured on the ensemble ICs: **ε₃ = 0.0013 / 0.0070 / 0.0068** for 0–5% / 20–30% / 30–40%,
i.e. zero. Triangular flow is a pure fluctuation observable, so no ensemble IC can produce it,
and a 1-D radial solver cannot represent it at all.

`n_average` / `event_offset` (MCGCollisionDensity2D.jl, threaded through `CFG2D`) select a
single event instead. Six events at 20–30%:

| | ev01 | ev02 | ev03 | ev04 | ev05 | ev06 | ensemble |
|---|---|---|---|---|---|---|---|
| ε₂ (entropy) | 0.323 | 0.200 | 0.443 | 0.305 | 0.331 | 0.430 | 0.328 |
| ε₃ (entropy) | 0.114 | 0.223 | 0.074 | 0.099 | 0.135 | 0.030 | **0.007** |
| T_max / ensemble peak | 1.26 | 1.22 | 1.23 | 1.20 | 1.09 | 1.24 | 1.00 |

ε₂ fluctuates about a nonzero mean (the almond); ε₃ has no mean and is pure fluctuation.

### 🔴 The solver did not survive a lumpy IC, and said it had

A single event's hot spots are set by the sub-nucleon width W = 0.5 fm. The shear sector could
not resolve their gradients: |π|/P ran past 1 and then to 1e7–1e12, P + Π went negative,
recovery began failing in bulk, and the solve cascaded. Two things made this worse than a crash:

* **`run_sim_2d!` returned `ok = true` throughout.** `state_ok_2d` checks only that every cell
  is finite and above the floors — so `ok` was correct by its own definition and useless as a
  physics statement. Measured with the regulator off on ev02: **max|u| = 28.1 (N=200) and 32.7
  (N=300), dQ = 0.39 and 0.54**, with 729k and 1.17M recovery failures. Half the conserved
  charge left the grid and the run reported success.
* **Resolution does not fix it.** The v_n it reports differ at every resolution.

The sector split identifies it: at N=200 the **ideal** run is perfectly stable (max|u| = 1.94,
dQ = 8.7e-4, min(P+Π) = 6.11e-2 flat), and `shear+bulk, no diffusion` diverges exactly as the
full system does. It is the shear sector, not the charge sector.

`run_sim_2d!` now also returns `maxu` and `dQ` so a caller can disbelieve `ok`. ⚠ that `maxu`
is over ALL interior cells including the dilute tail, so it is larger than the above-freeze-out
figure the gates assert on: 3.46 against 1.36 on ev02 at τ = 8.

### The fix is the regulator that was already there, switched off

`pi_clip_factor` (dissipation2d.jl) caps the *evolved* π component-wise at f·|P|. It defaults
to −1.0 (off), inherited from the 1-D solver, whose smooth radial profile never needs it. At
f = 1 on ev02:

| N | dx | max\|u\| | dQ | min(P+Π) | max\|π\|/P | v₂ | v₃ |
|---|---|---|---|---|---|---|---|
| 200 | 0.160 | 1.39 | 3.1e-6 | +3.78e-2 | 0.408 | 0.22258 | 0.14651 |
| 300 | 0.107 | 1.40 | 9.8e-6 | +3.80e-2 | 0.400 | 0.22266 | 0.14473 |
| 400 | 0.080 | 1.40 | 2.4e-6 | +3.80e-2 | — | 0.22259 | 0.14402 |

**v₃ converges to 1.2% from N=200 to N=300** (1.7% to N=400).

**It does not depend on the cap value**, which is what makes it a measurement rather than a
property of the regulator — v₃ = 0.14651 / 0.14605 / 0.14605 / 0.14605 at f = 1 / 2 / 5 / 10,
and 0.14764 at f = 0.5. Any finite cap stops the runaway; the converged answer is the same.

**Inertness is the licence for using it at all**, and it is measured: on the smooth ensemble IC,
clip on vs off agrees to Δv₂ = 4.1e-6, Δv₃ = 4.2e-7, Δmax|u| = 2.5e-6 — every printed digit, at
f = 0.5 through 10. The default stays **off** (1-D parity); it is set explicitly by G9 and by
`plot2d_evolution.jl`. Whether it should become the 2-D default is a decision, not a measurement.

### ε_n → v_n: the response

v_n is the harmonic of the transverse momentum density above freeze-out,
`V_n = Σ|S| e^{inφ_p} / Σ|S|`, `S = (T^{τx}, T^{τy})`.

| IC | ε₂ | ε₃ | v₂ | v₃ | v₂/ε₂ | v₃/ε₃ |
|---|---|---|---|---|---|---|
| ensemble 20–30% | 0.336 | **0.008** | 0.387 | **0.016** | 1.150 | — |
| ev01 | 0.331 | 0.107 | 0.319 | 0.159 | 0.963 | 1.49 |
| ev02 | 0.204 | 0.227 | 0.223 | 0.147 | 1.093 | 0.65 |
| ev03 | 0.456 | 0.077 | 0.441 | 0.067 | 0.968 | 0.87 |
| ev04 | 0.301 | 0.101 | 0.239 | 0.117 | 0.796 | 1.16 |
| ev05 | 0.340 | 0.147 | 0.263 | 0.189 | 0.776 | 1.28 |
| ev06 | 0.427 | 0.019 | 0.309 | 0.108 | 0.724 | 5.73 |

The single event produces **9.5× the ensemble's v₃**, and across the six events
**r(ε₂,v₂) = +0.833, r(ε₃,v₃) = +0.546**. ⚠ Six events is a weak statistic and r(ε₃,v₃) is not
stable under a single event changing — it read +0.772 before ev02 was corrected. Treat the ε₂
correlation as solid and the ε₃ one as suggestive; a response coefficient needs tens of events.
ev06's v₃/ε₃ = 5.7 is a small-denominator artefact (ε₃ = 0.019), not a large response.

The **Ψ₂ plane alignment is the tighter check**: (Ψ₂^momentum − Ψ₂^IC) mod π, in units of π/2,
reads 0.979 / 0.906 / 0.935 / 1.130 / 0.919 / 0.867 across the events and 0.984 for the
ensemble — clustered at 1, i.e. momentum builds perpendicular to the ε₂ plane, as it must. The
n=3 equivalent scatters over 0.39–1.47, expected since Ψ₃ is itself a fluctuating quantity.

### 🔴🔴 The single-event ICs were not reproducible — one draw in 8000

`BuildIC2D.jl events 20-30 2`, run twice, selected **different collisions**: event 2044
(N_coll 734) and event 2992 (N_coll 891), with the window multiplicity bounds moving
53.59–81.81 → 51.73–77.96. Seeding `MersenneTwister(seed)` was not enough.

Localised by elimination, not by guessing — two hypotheses died first (the global RNG alone; a
tie in the multiplicity sort, refuted by 8000 distinct multiplicities and a stable `sortperm`).
The `rng` stream itself is clean: the same impact parameter and the same next `rand(rng)` in
every process. Only `rand(rng, parts.nucl1)` moved. The type says why —
`NucleiWoodSaxon3D{…Metropolis_Hastings{3, density_WS_deformed, …}}` is a **stateful MCMC
chain**, and its *first* draw takes randomness from the global RNG, not from `rng`. Every later
draw is deterministic, which is what hid it:

* within one process, repeat calls agreed exactly, so it looked reproducible;
* across processes only event #1 of 8000 differed — but that moved its rank in the multiplicity
  sort, and the 20–30% window starts at rank 1601, so the selection at position 2 flipped;
* **5 of 6 events and all 3 ensembles were unchanged**, so it read as a one-off. (My first
  reading — that a stateful chain would poison every later event — was wrong, and the rebuild
  is what said so: the ensembles came back identical to 4 decimals.)

Fixed in `mcg_fields_grid` by seeding the global RNG **and burning one draw per chain**, since
seeding alone pins the second build in a process but not the first (measured: event #2 became
byte-reproducible while event #1 still moved, 207 / 4579 / 207). Verified: three independent
processes now select 207 / 2992 / 4535 and produce **byte-identical** CSVs.

`mcg_fields_grid` now returns `sel_idx` / `sel_ncoll`, `build` prints them and writes them to
the metadata, and **G9 asserts `selected_events == [2992]`** — so a regeneration that picks a
different collision fails loudly instead of silently re-measuring a different event.

⚠ All ev02 numbers in this section are the corrected (2992) event. The ensemble numbers in §6i,
and the 43-cell clamp measurement, are unaffected — those ICs came back identical.

### Cost

Pinned to 12 of 24 cores with foreign jobs on the machine (`taskset`, load recorded); **relative**
numbers are sound, absolute ns/cell-step is not portable.

| IC | N=150 | N=200 | N=300 | N=400 |
|---|---|---|---|---|
| ensemble, ns/cell-step | 2213 | 1858 | 1675 | 1634 |
| single event, ns/cell-step | 1797 | 1715 | 1605 | 1572 |

**A fluctuating IC costs no more than a smooth one** — slightly less, since it is a smaller
fireball. But an *unregulated* one costs 3.8×: 6511 ns/cell-step at N=200 (82.6 s vs 21.7 s),
5566 at N=300 (236 s vs 67.9 s), with 729k/1.17M recovery failures. **Wall time per step is
therefore a usable early-warning signal** — a run that has gone unphysical is also slow, because
it spends its time on MOOD escalation retries.

**Per-sector cost, resolved.** `bench2d.jl` left this open because single-rep timings put "all
three sectors" below "shear alone". With 3 reps and medians, on the single event at N=200
(two independent runs):

| | ideal | +shear | +bulk | +diffusion | all three |
|---|---|---|---|---|---|
| run 1 | 15.15 s | +26.9% | +21.4% | +26.7% | +31.1% |
| run 2 | 16.67 s | +32.1% | +19.2% | +28.5% | +29.4% |

Rep spread is 3.4–11.8%, so shear, diffusion and all-three are not separable from one another —
but bulk is clearly the cheapest addition, and **the three sectors together cost about what the
most expensive one costs alone**. They are not additive: the per-step cost is dominated by the
shared primitive-recovery and relaxation passes, not by the individual closures. That is the
resolution of the question `bench2d.jl` left open, and it reproduces across both runs.

### 🟠 OPEN: the charge current is over its bound in hot spots

Measured on ev02 (regulated shear, stable run), max |ν|/n **above freeze-out**:

| τ [fm/c] | 1.0 | 2.0 | 4.0 | 8.0 |
|---|---|---|---|---|
| single event, `nu_clip` off | **1.455** | 0.410 | 0.207 | 0.079 |
| single event, `nu_clip` = 1 | **1.214** | 0.924 | 0.207 | 0.079 |
| ensemble, either | 0.250 | 0.155 | 0.090 | 0.023 |

On the ensemble the first-order current is comfortably inside its domain. On a single event it
reaches **1.46 at τ = 1 — 5.8× the ensemble, and past 1**, i.e. outside where a first-order
diffusion current means anything, while the run stays stable and conserves charge to 3e-6, so
nothing announces it.

`nu_clip_factor` does bind there (1.455 → 1.214) but it does **not** bring the current back
inside its domain, and at τ = 2 it is *higher* with the regulator on (0.924 vs 0.410) — capping
the current early leaves more charge to be moved later. Either way it changes the charm field by
only **1.6e-4 of peak**, with n_max identical to five digits at every τ. So the excursion lives
in cells carrying negligible charm: an applicability flag, not a source of error in n(x,y). The
regulator is not the answer here and is left off. Do not quote a charm-diffusion number from a
single-event run at τ ≲ 2 without saying this.

⚠ These are the corrected (2992) event. The pre-fix ev02 gave 3.95 at τ = 1; the excursion is
strongly event-dependent, which is itself a reason not to quote one event's number as a bound.

### Ladder

**12/12 pass** with G9 added (`test_fluctuating_ic2d.jl`), on ICs rebuilt after both the map fix
and the RNG fix.

---

## 6k. Correctness pass — Gubser (G1), and physical results

### 🔴 The analytic acceptance test had been dropped

The §6 plan listed `G2 | Gubser ideal + viscous | analytic`. The implemented ladder renumbered
around it and it was never written, which left the solver with **no comparison against an exact
solution**: G0 is Bjorken (transversally uniform, so it exercises none of the 2-D machinery), and
every other gate compares against the 1-D solver, against itself at another resolution, or against
a physical expectation. `src/gubser.jl` existed but only for `Grid1D`.

`test_gubser2d.jl` (G1) closes that. Gubser flow is azimuthally symmetric, which is the point: the
solver is told nothing of that, so a Cartesian (x,y) run tests accuracy against truth *and* whether
the discretisation manufactures azimuthal structure out of a radially symmetric solution.

**The reference is validated, not assumed** — two preliminaries run before the solver is touched:

| check | result |
|---|---|
| EOS actually conformal over the Gubser range, max\|e/(3P) − 1\| | **4.2e-13** |
| analytic solution satisfies ∂_μ(s u^μ) = 0, FD residual (validates T *and* u together) | **3.7e-9** |

(`ConformalHQEOS` carries a *massive* heavy-quark Boltzmann sector on top of the conformal light
sector; it is suppressed here by the tracer fugacity α = −20, and the residual is what is quoted.)

### Result: clean second-order convergence to the exact solution

τ = 1 → 2 fm/c, errors inside r ≤ 3 fm:

| N | dx [fm] | L2(T) | L∞(T) | L2(u) | x↔y | ring spread of T/T_exact | entropy error |
|---|---|---|---|---|---|---|---|
| 100 | 0.200 | 3.287e-3 | 8.17e-3 | 7.73e-3 | 1.8e-14 | 5.48e-3 | −1.28e-3 |
| 200 | 0.100 | 8.809e-4 | 2.38e-3 | 1.92e-3 | 5.1e-15 | 1.86e-3 | −3.54e-4 |
| 400 | 0.050 | 2.257e-4 | 6.34e-4 | 4.57e-4 | 5.6e-15 | 6.41e-4 | −9.56e-5 |

**Convergence order: T 1.90 → 1.96, u 2.01 → 2.07.** That is the formal order of MUSCL + SSPRK2 on
smooth data, and it settles a question G4 left ambiguous — G4 measured "order 0.90 in dx", but that
is convergence toward the *1-D solver's* answer, which carries its own error; against an exact
solution the scheme is second order.

**x↔y at 5e-15** — round-off. The Cartesian grid does not break the symmetry of the solution.

⚠ Two metrics in the first version of this gate were wrong, and both failed for that reason:

* *ring spread* binned raw T by radius. Cells in one bin sit at different radii, so the "spread"
  was the genuine radial variation of T across the bin width — it does not converge (it read a flat
  0.11 at every resolution) and is not an error. Normalising each cell by `T_exact(r_cell)` isolates
  grid imprinting, which then converges as above.
* *entropy* was asserted to be conserved in a fixed disc. Gubser flow **expands**, so entropy
  legitimately leaves: the drift converges to a physical **−11.6%, the same at every resolution**,
  which is how you can tell it is not an error. The meaningful quantity is the error against the
  analytic entropy in the same disc, which converges at ~2nd order (last column above).

### Physical results — `physics2d.jl`

Three centrality classes and two single events, N = 300, τ = 0.4 → 10 fm/c, η/s = ζ/s = 0.10.
`plots2d/physics_{v2,radialflow,lifetime,entropy}.*`, `plots2d/gubser_{T,ux,convergence}.*`.

| IC | ε₂(τ₀) | ε_p(4) | ε_p(8) | ε_p/ε₂ | ⟨u_T⟩(8) | A_fo(4) [fm²] | ΔN_c/N_c |
|---|---|---|---|---|---|---|---|
| 0–5% | 0.0852 | 0.0183 | 0.0381 | 0.447 | 0.695 | 247.1 | −3.0e-5 |
| 20–30% | 0.3362 | 0.1143 | 0.1521 | 0.452 | 0.636 | 153.5 | −1.5e-4 |
| 30–40% | 0.4092 | 0.1523 | 0.1744 | 0.426 | 0.651 | 125.0 | −3.0e-4 |
| 20–30% ev01 | 0.3312 | 0.1195 | 0.1668 | 0.504 | 0.779 | 157.3 | +4.5e-6 |
| 20–30% ev02 | 0.2036 | 0.0686 | 0.0968 | 0.476 | 0.807 | 160.6 | −4.1e-6 |
| 0–5% ideal | 0.0852 | 0.0209 | 0.0402 | 0.472 | 0.592 | 224.3 | −3.0e-4 |
| 30–40% ideal | 0.4092 | 0.1776 | 0.2059 | 0.503 | — | 106.7 | −2.9e-3 |

`ε_p` is the standard stress-tensor momentum anisotropy over the whole fireball. ⚠ The
freeze-out-restricted `v₂` is *not* usable late: by τ = 8 the 30–40% class has 15 fm² above T_fo, a
handful of cells, and `v₂` there read 0.95. That is a measurement artefact, not flow.

Four things here are physics with a known sign, and all four come out right:

* **ε_p increases with centrality**, tracking ε₂ — and **ε_p/ε₂ = 0.43–0.50 across every class and
  both single events**, i.e. a near-universal linear response, which is the defining hydrodynamic
  behaviour.
* **Viscosity suppresses elliptic flow**: ideal 0.0402 vs viscous 0.0381 at 0–5% (−5%), and
  0.2059 vs 0.1744 at 30–40% (−15%) — a larger suppression in the smaller system.
* **Viscosity increases radial flow**: ⟨u_T⟩(8) = 0.695 viscous vs 0.592 ideal at 0–5%. Opposite
  sign to its effect on ε_p, which is the textbook combination.
* **Lifetime orders with size**: T(0) crosses T_fo between τ = 9–10 (20–30%) and 7–8 fm/c
  (30–40%); 0–5% is still above at τ = 10.

**Charm number is conserved to 3e-6 … 3e-4.** ⚠ the first version of this script reported a drift of
exactly **+24.0** = τ_f/τ₀ − 1: `iDtau` *is* τ·J^τ and I multiplied by τ again.

### The second law, and what the ideal run does

**Viscous entropy rises monotonically in every run — it never decreases at any of the 15 sampled
times.** Nothing in the scheme imposes that; Israel–Stewart guarantees it in the continuum, a
discretisation need not. Production is +21.1% / +26.2% / +28.7% for 0–5% / 20–30% / 30–40%: more in
the more peripheral system, as the gradients are larger relative to its size.

The **ideal** runs lose 0.16%, and the loss does *not* shrink with resolution (−0.00121 / −0.00149 /
−0.00162 at N = 150 / 225 / 300), so it is not plain numerical diffusion. Localised by splitting
S(τ) by radius and temperature:

| τ | 1.0 | 2.0 | 4.0 | 7.0 | 10.0 |
|---|---|---|---|---|---|
| ΔS/S | **+1.6e-4** | **+1.0e-4** | −1.6e-4 | −7.3e-4 | −1.61e-3 |
| fraction of S below T_fo | 0.004 | 0.009 | 0.039 | 0.200 | **0.565** |
| fraction of S beyond r = 10 fm | ~0 | 9e-6 | 0.003 | 0.083 | **0.277** |

Ideal entropy is conserved to **1.6e-4 while the fireball is hot and compact**, and the drift
appears only as matter becomes cold and dilute (56% of the entropy is below freeze-out by τ = 10)
and approaches the box edge (0.5% beyond r = 15 fm of an 18 fm half-box). Together with G1 — where
the entropy error converges at 2nd order in a region with no cold tail — that places the drift in
the vacuum/floor treatment and the outer boundary, not in the core algorithm.

### Ladder

**13/13**, G1 added.

🪤 The Julia soft-scope trap bit **three times** in this session's scripts (`base`, `τ` twice) — each
time in a top-level `for`. It is in the project notes and it still costs a run every time.

---

## 6l. Second correctness pass — conservation identities, sound, and the charm sector

### The two exact Milne identities (the planned G5 was only ever done for charge)

With g = diag(−1,1,1,τ²), √−g = τ, Γ^τ_{ηη} = τ:

* **ν = τ:** d/dτ[τ ∫T^{ττ}] = −∫(P + Π + π^η_η). Has a source — this is where a Milne
  geometric-term error would hide.
* **ν = x:** d/dτ[τ ∫T^{τx}] = 0. **No source at all.** The ICs have u = 0, so total transverse
  momentum starts at zero and must stay there while a lumpy event generates plenty of it locally.

| | result |
|---|---|
| net transverse momentum, τ∫T^{τx} / τ∫\|S\| | **1e-6 … 8e-6** over every run |
| energy identity, relative residual (production CFL) | ~5e-3 |

The energy residual needed chasing. It was **identical (0.1976) at N=150 and N=300**, so not spatial;
refining my τ-stencil dropped it and then it **saturated**, so not the stencil either. Two controls
settled it:

* **CFL scan** (viscous): 4.47e-3 → 1.15e-3 → 6.67e-4 as CFL halves. It converges with the
  *solver's* timestep.
* **Ideal** (no dissipative sectors, hence no operator splitting): 6.23e-3 → 1.72e-3 → 6.01e-4 with
  dτ, converging at ~2nd order with **no floor at all**.

So the geometric source terms are right, and the viscous floor is the **first-order operator
splitting** between the hydro step and the dissipative relaxation — which `main2D.jl` documents as
deliberate ("inside an already first-order splitting"). At production CFL = 0.15 it is 5e-3.

### Sound: the first quantitative test of the VISCOUS sector against theory

`bc2d.jl`'s `:periodic` carries the comment "provided for the sound-wave benchmark (gate G3)".
That benchmark was never written. Uniform background at rest, τ₀ = 40 fm so θ = 1/τ = 0.025 fm⁻¹ is
small against ω ≈ 0.5 fm⁻¹, amplitude 1e-3, tracking the complex Fourier amplitude of the k-mode.

**Sound speed**, ideal, three wavelengths (L = 4, 6, 8 fm):

| c_s measured | 0.53807 | 0.53808 | 0.53812 |
|---|---|---|---|
| exact √c_s² | 0.54272 | 0.54272 | 0.54272 |

**0.85% low and wavelength-independent to 5 digits** — non-dispersive, as sound must be. The offset
is the background cooling over the 20 fm measurement window.

**Attenuation**, L = 6 fm, against the Navier–Stokes/IS prediction Γ = (4/3)η k²/2(e+P):

| η/s | Γ measured − floor | predicted | ratio |
|---|---|---|---|
| 0.01 | 0.00440 | 0.00412 | **1.068** |
| 0.02 | 0.00880 | 0.00824 | **1.067** |
| 0.04 | 0.01756 | 0.01649 | **1.065** |

Exactly linear in η/s with a constant 6.6% offset — the Bjorken expansion the static dispersion
omits. **The shear sector reproduces the theoretical attenuation to 7%.**

⚠ Two of my own errors, both in the *test*: the first version used `cos(kx)` with u = 0, which is a
**standing** wave — its Fourier coefficient oscillates through zero, the phase does not advance, and
it measured c_s = 0.13 against 0.54. And the first damping reference mixed unit systems (the code's
`viscosity()` carries an internal `invfmGeV`), inflating the predicted Γ by ~26× and making the
solver look wrong by a factor of 17. In consistent natural units τ_π = 0.06 fm, so ωτ_π ≈ 0.03 and
**Navier–Stokes is the correct limit**, not the IS cubic I had thought was needed.

### 🔴 The charm sector: the sign is right, and the "shortfall" was the vacuum gate

The centrality scan found ⟨r²⟩ of the charm *decreasing* with D_sT (34.9 → 21.7 fm² at τ = 8), which
looks like a sign error. It is not. On a **uniform-temperature** background, where ∇α ∥ ∇n and the
answer must be ordinary Fick diffusion:

| D_sT | ⟨r²⟩(0) → ⟨r²⟩(12) | slope | slope/4D_s |
|---|---|---|---|
| 0 | 6.9595 → 6.9610 | 1.2e-4 | — (no spurious diffusion) |
| 0.0582 | 6.9595 → 7.3554 | 0.03307 | 0.216 |
| 0.1163 | 6.9595 → 7.7395 | 0.06527 | 0.213 |
| 0.2326 | 6.9595 → 8.4853 | 0.12806 | 0.209 |

It **broadens**, and the slope is **exactly linear in D_sT** (ratios 1.974, 1.962 against 2.000). So
the fireball result is real physics: the current drives the *fugacity* α uniform, not the density,
and with a hot centre uniform α means n ~ n_eq(T), which is peaked — charm is pulled inward.

The constant 0.21 shortfall against the code's own `D = (D_sT/T)/fmGeV` was **not** the relaxation
time (τ_n = 0.025–0.4 fm; scaling `tauN_coeff` 16× moved the slope by 1%). It is the **density-gated
vacuum ramp** — the D6 fix — which throttles κ linearly between n = 1e-6 and 2e-3:

| α | n_bg | vacuum weight | slope/4D_s |
|---|---|---|---|
| −6 | 3.35e-4 | 0.167 | 0.213 |
| −4 | 2.47e-3 | 1.000 | **1.021** |
| −2 … +2 | ≥1.8e-2 | 1.000 | **1.021** |

**Above the ramp the realized diffusion matches the requested D_s to 2%.** My test background had
been sitting inside it. ⚠ Practically: the ramp throttles charm transport wherever n < 2e-3 fm⁻³,
which in a real fireball is a large outer region — by design, but it means the *effective* D_s there
is below the nominal one. Worth stating before quoting a diffusion number from the dilute edge.

### Physics scans — `physics_scans.jl`

Six centrality classes (ε₂ = 0.085 … 0.484), N = 250, τ → 8 fm/c.

| class | ε₂ | ε_p viscous | ε_p ideal | suppression |
|---|---|---|---|---|
| 0–5% | 0.0852 | 0.0381 | 0.0402 | **5.2%** |
| 5–10% | 0.1610 | 0.0746 | 0.0796 | 6.3% |
| 10–20% | 0.2384 | 0.1105 | 0.1197 | 7.7% |
| 20–30% | 0.3361 | 0.1520 | 0.1705 | 10.8% |
| 30–40% | 0.4091 | 0.1743 | 0.2060 | 15.3% |
| 40–50% | 0.4842 | 0.1917 | 0.2411 | **20.5%** |

ε_p rises monotonically with centrality, and the **viscous suppression grows monotonically from 5%
to 21%** — smaller systems are more sensitive to viscosity, which is the textbook result.

Viscosity scan at 20–30%, η/s = 0 → 0.24 (ζ = 0):

| η/s | 0.00 | 0.02 | 0.05 | 0.08 | 0.12 | 0.16 | 0.24 |
|---|---|---|---|---|---|---|---|
| ε_p(8) | 0.1705 | 0.1643 | 0.1559 | 0.1483 | 0.1392 | 0.1311 | 0.1175 |
| ⟨u_T⟩(8) | 0.4968 | 0.5141 | 0.5395 | 0.5619 | 0.5889 | 0.6120 | 0.6522 |
| ΔS/S | −0.0025 | +0.027 | +0.065 | +0.099 | +0.138 | +0.170 | +0.223 |

All three monotone and in the right direction: shear viscosity **suppresses elliptic flow (−31%),
enhances radial flow (+31%), and produces entropy**, with the ideal run at ΔS/S ≈ 0.

`plots2d/scan_{centrality,response,viscosity,charm}.*`.

---

## 6m. VISCOUS GUBSER (G1v) — the last analytic gap closed

The plan asked for "Gubser ideal + viscous". §6k did the ideal half; this is the viscous one, and
it is now the only test in the ladder that compares the **nonlinear** shear sector against an exact
solution (sound waves cover the linear regime, everything else compares against the 1-D solver or
against a sign).

### The reference, derived rather than quoted

Gubser flow is a fixed point of the conformal symmetry, so the **kinematics are viscosity-independent** —
only T and π change. Weyl-rescaling Milne by 1/τ² into de Sitter leaves the fluid at rest, with
θ̂ = 2tanhρ and σ̂^η_η = +(2/3)tanhρ. Writing π̄ ≡ π^η_η/(e+P) — Weyl-invariant, so the *same number*
in Milne — energy conservation and the IS shear equation with δ_ππ = (4/3)τ_π reduce to

    dT̂/dρ = −(2/3)T̂ tanhρ + (1/3)T̂ π̄ tanhρ
    dπ̄/dρ = −(4/3)π̄² tanhρ − π̄/τ̂_π + (4/15) tanhρ,      τ̂_π = 5(η/s)/T̂_nat

The δ_ππ term cancels the (8/3)π̄tanhρ from the chain rule exactly, which is why the second equation
is this clean.

**Three validations of that reference, all before the solver is touched:**

| check | result |
|---|---|
| η/s → 0 must integrate to T̂ = T̂₀cosh^{−2/3}ρ, which via cosh²ρ = Den/(4q²τ²) is the code's own `gubser_temperature` | **3.56e-11** |
| π̄ must relax onto Navier–Stokes, π̄_NS = (4/3)(η/s)tanhρ/T̂_nat | 2.7% (η/s=0.005), 10.4% (0.02) |
| the attractor: seeding π̄ at NS vs at 0 must give the same solution | 6.0e-5, 2.4e-3 |

### Result

τ = 1 → 2 fm/c, errors inside r ≤ 3 fm:

| N | L2(T), η/s=0.005 | L2(π̄) | L2(T), η/s=0.02 | L2(π̄) |
|---|---|---|---|---|
| 100 | 3.242e-3 | 5.284e-2 | 3.146e-3 | 4.992e-2 |
| 200 | 8.689e-4 | 1.699e-2 | 8.391e-4 | 1.790e-2 |
| 400 | 2.215e-4 | 6.756e-3 | 2.101e-4 | 7.742e-3 |
| **order** | **1.97** | **1.33** | **2.00** | **1.21** |

Temperature at full second order, shear converging at ~1.2–1.3 (π is limiter-sensitive and derived
through the tracelessness projection). x↔y stays at 1e-14.

### 🪤 Three traps, all mine, and how each was caught

1. **Backward ODE integration is exponentially unstable.** The relaxation −π̄/τ̂_π is anti-damping in
   reverse; measured, it dies at |Δρ|/τ̂_π = 16–19 for every η/s (ρ = −0.32 at η/s = 0.002, −0.69 at
   0.005, −2.77 at 0.02) — exactly where 1e-16 has grown to O(1). Smaller η/s dies *sooner*, which
   is the giveaway. Fixed by integrating forward only, from the analytically-known ideal T̂ at ρ_min
   onto the attractor.

2. **The sign of σ̂^η_η.** The system is invariant under π̄ → −π̄ with both source terms flipped, so a
   wrong sign looks perfectly self-consistent and only a comparison against the solver exposes it.
   **Anchored on Bjorken, not assumed**: there P_L = P − (4/3)η/τ, i.e. π^η_η < 0, and G0 confirms
   the code reproduces it (piEta = −8.8e-1). In de Sitter the η direction is the one that does *not*
   expand — the mirror image — so the sign is the opposite one.

3. **τ_π in GeV instead of fm⁻¹**, the same trap as the sound gate: it makes τ̂_π and hence π̄_NS a
   factor invfmGeV = 5.07 too large. Diagnosed by measuring σ^η_η from the solver's *own* velocity
   field: 2ησ^η_η/(e+P) with the sound gate's η normalisation gave +0.00363 against the solver's
   +0.00345, 5% — which is what identified the missing factor rather than a solver defect.

After all three, π̄ agrees pointwise at **1–3%** and T at **0.06%** at N = 200.

### Ladder

**14/14.** The analytic coverage is now: Bjorken (G0), ideal Gubser (G1), **viscous Gubser (G1v)**,
sound speed and attenuation, the two Milne conservation identities, and the second law.

---

## 6n. BULK VISCOSITY vs THEORY (Gs) — the last untested sector

Gubser is conformal, so no exact solution can constrain ζ: G2 and the 1-D comparison only check the
bulk sector against another implementation. Sound does constrain it —
Γ = ½k²[(4/3)η + ζ]/(e+P) — so running with η = 0 isolates it.

### 🔴 ζ is a Lorentzian, not (ζ/s)·s

`SimpleBulkViscosity` is peaked at T = 0.175 GeV with width 0.024:
ζ = ζs_peak/(1 + ((T−0.175)/0.024)²)·invfmGeV·s. **At the shear gate's background (T = 0.35) that
factor is 1/54 = 0.018** — bulk is effectively switched off there. The test therefore runs *on* the
peak.

### Magnitude, at T = 0.175

| ζ/s | Γ − floor | Navier–Stokes | ratio |
|---|---|---|---|
| 0.02 | 0.01258 | 0.01237 | **1.018** |
| 0.05 | 0.03156 | 0.03091 | **1.021** |
| 0.10 | 0.06402 | 0.06183 | **1.035** |

### Temperature dependence — the Lorentzian shape, not just its normalisation

| T₀ | lorentz(T₀) | ⟨lorentz⟩ | Γ − floor | ratio using T₀ | ratio using ⟨lorentz⟩ |
|---|---|---|---|---|---|
| 0.175 | 1.0000 | 0.9657 | 0.03156 | 1.021 | **1.057** |
| 0.190 | 0.7191 | 0.8473 | 0.02587 | 1.263 | **1.072** |
| 0.210 | 0.3198 | 0.4174 | 0.01156 | 1.404 | **1.075** |
| 0.250 | 0.0929 | 0.1170 | 0.00273 | 1.356 | **1.076** |

⚠ The middle column is a trap I fell into: ζ changes by 3× across the Lorentzian's width and the
Bjorken background **cools ~4% during the run**, so evaluating the Lorentzian at the *initial*
temperature is wrong — at T₀ = 0.175 the run drifts off the peak, at T₀ = 0.21 it drifts toward it.
That produced a ratio rising 1.02 → 1.40 with T₀, which is the drift and not the solver. With the
run-averaged factor the ratio is **constant at 1.057–1.076 across a factor of 8.5 in ζ**.

That constancy is the point: a coefficient error would scale with ζ, a background effect does not.
The residual ~7% is the same offset the shear channel shows (1.073/1.072/1.071 at η/s =
0.01/0.02/0.04), i.e. the Bjorken expansion θ = 1/τ that the static dispersion relation omits.

**Both dissipative sectors are now quantitatively confirmed against theory to ~7%**, and the sound
speed to 0.55%.

### Gate

`test_sound2d.jl` (Gs) folds all three into the ladder: sound speed, shear attenuation linear in
η/s with a constant ratio, and bulk attenuation at two points on the Lorentzian with the ratio
required to be the same at both — so the temperature dependence is gated, not just the magnitude.

---

## 6o. Sub-percent: how far it goes, and where it stops

> 🔴 **RETRACTED 2026-09-02 — see §6q.** The conclusion below, that "the realized shear viscosity is
> ~3.4–4.0% above (4/3)(η/s)s/(e+P)" and that this is a normalisation question about a function
> shared with the 1-D solver, is **WRONG**. The 4% was my sound-wave *initialisation* exciting the
> backward mode, not the solver. Measured directly, π matches its target to 0.02%, and with the exact
> eigenmode the damping matches theory to 0.2–0.3%. The scans below are still correct as measurements
> — they are what established that the effect is independent of resolution, timestep, amplitude, τ_π
> and τ₀, which is precisely why it looked like a coefficient error. Kept in place, dated.

The sound gate's ~7% was attributed to the Bjorken background. That is a sharp prediction — the
offset must fall like 1/τ₀ — and it half holds:

| τ₀ | 20 | 40 | 80 | 160 | 320 |
|---|---|---|---|---|---|
| excess in Γ | 11.07% | 7.15% | 5.05% | 3.96% | 3.41% |
| c_s error | 0.933% | 0.433% | 0.176% | 0.046% | **0.020%** |

The c_s error vanishes cleanly: **the ideal sector reaches sub-percent, and then two more decades**.
Γ does not — it fits **excess = 2.86% + 176/τ₀ %**, a 1/τ₀ piece on top of a constant.

That constant survives everything:

| excluded | evidence |
|---|---|
| resolution | 3.83 / 3.96 / 4.07% at N = 96 / 128 / 192 (converged, rising slightly) |
| timestep / operator splitting | 1.0396 / 1.0397 at CFL = 0.15 / 0.075 |
| perturbation amplitude | 1.0397 / 1.0396 at 1e-4 / 1e-3 |
| relaxation time | saturates at 1.040 as τ_π → 0 (Cs = 0.05 / 0.2 / 0.8 → 1.0244 / 1.0396 / 1.0404) |
| the background estimator | fitting Γ against k² puts the background in the intercept; slope still gives **1.0337** |
| the entropy definition | mine vs the code's: 92.270229 both, ratio 1.000000 |

and the constitutive relation is right by hand: the code's `ns_shear_target_2d` is π_NS = −2ησ, and
for Bjorken that gives the textbook −(4/3)η/τ.

**So the realized shear viscosity is ~3.4–4.0% above (4/3)(η/s)s/(e+P).** That is a normalisation
question about what η the code intends, and `viscosity()` is shared with the 1-D production solver —
so it is not a 2-D bug to fix here. Sub-percent on the dissipative coefficients needs that decision
first.

---

## 6p. P9 — a 2-D freeze-out surface and Cooper-Frye yield

`freezeout2d.jl`. The surface is boost-invariant and parameterised as τ = τ_fo(x,y), the last time
each transverse cell crosses T_fo downwards, with
dΣ_μ = τ_fo(1, −∂_xτ_fo, −∂_yτ_fo, 0) dx dy dη. Conventions taken from the 1-D calibration:
T_fo = 0.156, m_π = 0.138, p_T ∈ [0.1, 5.0], `pion_yield_factor` = 2.0×2.5.

⚠ **(ħc)³**: dΣ_μp^μ carries fm³·GeV and d³p/E carries GeV², so the measure is (2πħc)³, not (2π)³.
Omitting it returned dN/dy = 8.8 instead of ~1300.

### Yields

| class | dN_π/dy | ratio to 0–5% |
|---|---|---|
| 0–5% | 1266.0 | 1.000 |
| 5–10% | 1020.4 | 0.806 |
| 10–20% | 761.1 | 0.601 |
| 20–30% | 513.6 | 0.406 |
| 30–40% | 338.4 | 0.267 |
| 40–50% | 227.2 | 0.179 |

Bose statistics; Boltzmann runs 12% lower throughout. Negative-dΣ·p contributions are ≤0.06%.

### 🔴 The inherited normalisation does NOT carry over

The control is the 2-D solver seeded from the *same* radial profile the 1-D calibration used
(`initial_profiles_physical.csv`), run through the *same* Cooper-Frye:

**axisymmetric control 1087.4 against the 1-D calibration's 1339.63 — a ratio of 0.812.**

So a 2-D re-derivation of `Norm` would land ~23% above the inherited value. That is the number P9
was asking for, and it says the caveat in `BuildIC2D.jl`'s header is real and quantified rather than
hypothetical.

⚠ It is **not yet attributed**. Candidates, none excluded: the 1-D calibration ran through Fluidum's
`spectra_internal`, not this Cooper-Frye, so the two may differ in feed-down or statistics
conventions; the 1-D profile is tapered (`taper_width = 1.0`) while the 2-D IC carries its own cold
tail; and this surface omits δf. Until one of those is pinned down, **quote the ratio, not the
absolute yield.**

### What is trustworthy now

The *shape* — the ratios above are independent of the overall normalisation, and they are the
quantity to compare against ALICE's measured centrality dependence. I have not done that comparison
here because it needs the published table rather than a recalled number.

⚠ 335–405 cells per run re-heat above T_fo after first freezing (3.6–5.0% of the hot cells), which a
single-valued τ_fo(x,y) cannot represent — the 2-D analogue of the non-bijective-contour problem
`FreezeOutContour.jl` documents in 1-D. Reported by the script rather than assumed away.

---

## 6q. The 4% was mine, not the solver's — sub-percent reached

§6o reported a hard ~4% floor in the sound attenuation and concluded the realized η was 4% high.
That was wrong, and the way it was wrong is worth keeping.

### What the scans could not see

The excess was independent of resolution, timestep, amplitude, τ_π, τ₀ and the estimator, and it was
**the same 1.0345 for η/s = 0.01, 0.02 and 0.04**. A coefficient error looks exactly like that. What
it actually was: the initialisation used the *ideal* eigenvector — δu in phase with δT, and π = 0 —
which is wrong at O(Γ/ω) ≈ 1.5%. That residue excites the backward-propagating mode, |c(τ)| beats,
and a straight-line fit to log|c| returns a window average. **The eigenvector error scales with η,
and Γ scales with η, so the ratio is η-independent** — which is why every scan came back flat.

### What caught it

Measuring π **directly** against its target instead of through the dispersion relation:

| η/s | \|π^xx\| / \|−2ησ^xx\| | phase offset | ωτ_π |
|---|---|---|---|
| 0.01 | **0.99978** | 0.90° | 0.0158 rad = 0.90° |
| 0.02 | **0.99947** | — | — |
| 0.04 | **0.99856** | — | — |

π = 2ησ/(1 − iωτ_π), textbook Israel–Stewart, to 0.02%. Alongside: the regulator was **off**
(`pi_clip_factor = −1`), |π^xx|/P was 1.8e-4 – 7e-4 so nothing was near clipping, and transverse
momentum was conserved to **7e-12 – 1.2e-11** on the periodic box. The solver was never the problem.

The confirming symptom: splitting the fit window in three gave apparent ratios **1.275 / 0.484 /
0.918** — not a decaying exponential at all, but beats.

### Sub-percent, with the exact eigenmode

δu from ω/(wk) with the complex ω of the IS dispersion, and δπ from the IS response:

| η/s | ideal eigenvector | exact eigenmode | half-window split, ideal → exact |
|---|---|---|---|
| 0.01 | 1.03454 | **1.00337** | 0.089 → **0.0018** |
| 0.02 | 1.03466 | **1.00301** | 0.067 → **0.0019** |
| 0.04 | 1.03442 | **1.00213** | 0.023 → **0.0019** |

The half-split is the diagnostic that separates the two hypotheses: a genuine coefficient error
leaves the decay exponential, mode contamination does not.

### Gate Gs, now at τ₀ = 320 with the exact eigenmode

| quantity | agreement |
|---|---|
| sound speed | **0.05%** |
| shear attenuation, η/s = 0.01 / 0.02 / 0.04 | **1.00330 / 1.00287 / 1.00168** |
| bulk attenuation, T = 0.175 / 0.210 | **0.995 / 0.990** |
| half-window split | 0.005 |

**Every sector now agrees with theory at or below 1%**, and the gate asserts it: ratios in
[0.98, 1.02] for shear and a half-split below 0.01, so a future change that reintroduces either a
coefficient error or mode contamination fails.

---

## 6r. The benchmark figure set, and what breaks under exotic initial conditions

### `plot_benchmarks2d.jl` — the four cases with a known answer

| benchmark | reference | result |
|---|---|---|
| Bjorken | analytic (τs and τn conserved) | max rel. error in T over τ = 0.4–12: **9.27e-5** |
| Gubser, ideal | analytic (PRD82 085027) | L2(T) 3.29e-3 → 2.26e-4, **order 1.96** |
| Gubser, viscous | semi-analytic de Sitter ODE | L2(T) 3.15e-3 → 2.10e-4, **order 2.00** |
| Sound | Israel–Stewart dispersion | Γ/Γ_IS = **1.00334 / 1.00299 / 1.00210** |

`plots2d/bench_{bjorken, gubser_ideal_T, gubser_viscous_T, gubser_viscous_pi, sound, convergence}`.
The viscous-Gubser π̄ panel is the one worth looking at: the solver's shear sits on the ODE curve at
every radius and every time, which is the statement that the nonlinear shear sector is right.

⚠ The sound panel subtracts the ideal run, as gate Gs does. Without that subtraction the same
figure reads 0.964 / 0.983 / 0.992 — the ideal curve is not flat, because the perturbation grows
adiabatically as the background cools, and that offset is not viscous damping.

### `exotic_ic2d.jl` — deliberately nasty initial conditions

Every validated case so far is smooth or nearly so. These are not: multiplicative white noise on T at
10/30/60% correlated over 0.5 fm, the same at 30% correlated over **one cell**, five σ = 0.4 fm hot
spots reaching T = 1.34 GeV, a hollow ring, two blobs 8 fm apart, and a 0.5 × 12 fm filament.

**All nine run to completion. None crashes.** The worst values over the run (not the final state —
reading only the end is vacuous here, since most of these have no cell above T_fo left at τ = 8, so
max|u| comes back 0.00 and min(P+Π) comes back +Inf):

| case | max\|u\| | min(P+Π) | max\|π\|/P | ΔQ/Q | |
|---|---|---|---|---|---|
| smooth | 0.70 | +6.4e-3 | 0.533 | 1.0e-4 | ok |
| noise_10 | 0.80 | +6.2e-4 | 0.782 | 1.1e-4 | ok |
| noise_30 | 1.01 | +6.2e-4 | 1.000 | 1.1e-4 | ok |
| **noise_60** | 1.63 | **−4.0e-2** | 1.006 | 1.8e-4 | **inadmissible** |
| noise_cell | 0.92 | +6.1e-4 | 0.852 | 1.2e-4 | ok |
| **hotspots** | 2.84 | **−2.9e-2** | 1.119 | 4.9e-6 | **inadmissible** |
| ring | 1.21 | +5.4e-3 | 0.955 | 8.2e-5 | ok |
| binary | 0.84 | +1.3e-3 | 1.000 | 3.7e-4 | ok |
| filament | 1.24 | +6.4e-4 | 1.003 | 9.3e-4 | ok |

Charge is conserved to ≤9e-4 in every case, including grid-scale noise. The evolution is physically
sensible throughout (`plots2d/exotic_ics.png`): the hot spots each launch an expanding shock ring and
the rings intersect in a star pattern, the hollow ring implodes to a hot focus, the two blobs merge
across a compression ridge, and the filament expands transversely.

### 🔴 `Pi_clip_factor = 1.0` cannot guarantee P + Π > 0

The two failures are both min(P+Π) < 0 — the bulk pressure. `Pi_clip_factor` is off by default,
exactly as `pi_clip_factor` was before G9, so the obvious move is to switch it on. **It changes
nothing at f = 1.0**, to every printed digit. Scanning it on `hotspots` says why:

| Pi_clip | min(P+Π) | min(Π/P) |
|---|---|---|
| off | −2.944e-2 | −1.1077 |
| **1.0** | **−2.944e-2** | **−1.1077** |
| 0.5 | **+3.06e-2** | −0.5472 |
| 0.2 | +4.89e-2 | −0.2171 |

The regulator works exactly as designed — min(Π/P) tracks −f — but Π is capped against the pressure
**at relaxation time**, and P then falls ~10% before the state is next sampled. The realized bound is
therefore ≈ 1.1 f, and f = 1.0 leaves Π/P at −1.108: not enough. **f ≲ 0.9 is required for the
positivity it is supposed to provide, and f = 0.5 gives margin.** The flag does reach the model
(verified directly); this is a lag, not a wiring defect.

So: the solver survives grid-scale noise, hollow geometries, colliding blobs and filaments without
special handling, and the boundary of what it will do is 60% local fluctuations or 1.3 GeV hot spots,
where the bulk pressure goes negative unless the bulk regulator is set below 1.

---

## 6s. The physical single-event Pb+Pb initial condition, 0–5%

`BuildIC2D.jl events 00-05 4` (or `build(CFG2D(; cent_lo=0, cent_hi=5, n_average=1,
event_offset=k, dx=0.125))`). What actually fluctuates, from `MCGCollisionDensity2D`: Woods-Saxon
nucleon positions, per-participant `Gamma(k, 1/k)` weights, and the reduced-thickness generalised
mean, deposited as W = 0.5 fm Gaussians. Charm follows binary collisions, the soft entropy follows
participants, and the two keep separate geometries.

| | ev01 | ev02 | ev03 | ev04 | ensemble |
|---|---|---|---|---|---|
| event index / N_coll | 5014 / 2193 | 5301 / 2124 | 1487 / 2129 | 1044 / 2036 | — / 1787 |
| ε₂ of the seeded energy density | 0.166 | 0.046 | 0.210 | 0.090 | 0.085 |
| **ε₃** | **0.095** | **0.114** | **0.133** | **0.082** | **0.0018** |
| T_max [GeV] | 0.866 | 0.838 | 0.926 | 0.777 | 0.588 |
| N_charm | 29.20 | 28.28 | 28.35 | 27.11 | 23.79 |

ε₃ is 45–70× the ensemble value; T_max is 1.34–1.59× the ensemble peak. N_coll exceeds the ensemble
mean because the 0–5% window selects the highest-multiplicity events, and N_charm follows it.

Admissibility, N = 280 (dx = 0.129), `pi_clip_factor = 1.0`, `Pi_clip_factor = 0.5`, worst over the run:

| | max\|u\| | min(P+Π) | max\|π\|/P | ΔQ/Q | ic bad |
|---|---|---|---|---|---|
| ev01–ev04 | 1.62–1.72 | +2.9e-2 … +3.1e-2 | 1.00–1.07 | 7.6e-6 … 9.4e-6 | 0 |
| ensemble | 1.05 | +3.05e-2 | 0.567 | 1.4e-5 | 0 |

### 🔴 The IC grid spacing must divide the domain

Built at dx = 0.15 fm, every event reported **`ic bad = 8`** where the ensemble reported 0.
`collect(-14.0:0.15:14.0)` ends at **13.9**, because 28/0.15 is not an integer — the IC is short by
0.1 fm on the +x and +y edges and those solver cells have no data. Silent, small, and exactly the
kind of thing that becomes a mystery later. `BuildIC2D.jl` now asserts that dx divides 2·xmax;
0.25, 0.125 and 0.1 do, 0.15 does not. Rebuilt at dx = 0.125: `ic bad = 0` for all four.

### ⚠ The geometry is resolved at dx = 0.25; the peak temperature is not

Same event (index 5014) at three IC spacings:

| dx | grid | ε₂(entropy) | ε₃(entropy) | T_max |
|---|---|---|---|---|
| 0.25 | 113² | 0.0993 | 0.0758 | 0.7516 |
| 0.15 | 187² | 0.0993 | 0.0758 | 0.8016 |
| 0.10 | 281² | 0.0993 | 0.0758 | 0.8539 |

ε₂ and ε₃ agree to four digits at every spacing — flow observables are safe on the coarse grid. T_max
is still climbing at dx = 0.10, so anything driven by the hottest cells (charm production in hot
spots, |π|/P, the sub-nucleon structure) depends on the IC resolution and the choice must be quoted.
**dx = 0.125 is the one used here**, matched to the solver's own dx ≈ 0.129 — a finer IC would be
interpolated away on the solver grid.

### ⚠ The charm current is over its bound early, as at 20–30%

max|ν|/n above freeze-out reaches **1.64 (ev01) and 2.00 (ev03)** at τ = 1, falling to 0.13–0.14 by
τ = 8. Same statement as §6l: on a single event the first-order diffusion current is outside its
domain for τ ≲ 2, and it is worse at 0–5% than at 20–30% (1.46) because the hot spots are hotter.

Figures: `plots2d/{T,n}_{evolution,slices}_00-05_ev01.*` and `_00-05_ev03.*`.

---

## 6t. dx = 0.05 fm: the production runs are already converged

The benchmarks were effectively there already — Gubser at N = 400 over ±10 fm **is** dx = 0.05, and
the sound gate at N = 128 over 6 fm is dx = 0.047. The open question was the production case.

Physical single event `00-05_ev01`, IC at dx = 0.05, solver box ±18 fm, to τ = 8:

| N | dx [fm] | ε_p | v₃ | max\|u\| | max\|π\|/P | ΔQ/Q | wall |
|---|---|---|---|---|---|---|---|
| 200 | 0.180 | 0.05479 | 0.08671 | 1.69 | 1.002 | 9.3e-6 | 0.4 min |
| 280 | 0.129 | 0.05478 | 0.08682 | 1.70 | 1.030 | 8.6e-6 | 0.9 min |
| 400 | 0.090 | 0.05485 | 0.08729 | 1.71 | 1.029 | 7.2e-6 | 2.3 min |
| 560 | 0.064 | 0.05485 | 0.08740 | 1.71 | 1.000 | 4.3e-6 | 5.9 min |
| **720** | **0.050** | **0.05490** | **0.08748** | **1.72** | **1.000** | **2.7e-6** | **12.3 min** |

**ε_p moves 0.2% and v₃ 0.9% across a 3.6× change in dx**, with v₃ flattening (the last two differ by
0.1%). Charge conservation improves monotonically, 9.3e-6 → 2.7e-6. The seeded T_max is stable to
0.13%. So the production numbers quoted elsewhere in this document, taken at N = 250–300, are
converged; dx = 0.05 buys nothing except 14× the cost (1546 ns/cell-step at N = 720).

### 🪤 I contaminated my own first attempt

The first version of this table had N = 280 on a *different* initial condition. `BuildIC2D.jl` writes
`ic2d_00-05_ev01.csv` with no dx in the filename, and I launched the dx = 0.05 IC build and the
solver scan at the same time: the file was rewritten at 14:57:52, the N = 280 run had read the old
dx = 0.125 version at 14:57:20, and everything from N = 400 on read the new one. The giveaway was the
seeded T_max — 0.8629 for N = 280 against 0.8474 / 0.8480 / 0.8479 for the rest — and ε₂ jumping
0.1657 → 0.1588 between two rows that should differ only by resolution. Re-run on a single IC, the
sequence above is clean. Exactly the concurrency trap the project notes warn about, self-inflicted.

⚠ **The IC filename does not encode dx.** Two builds at different spacings collide silently. The
spacing *is* recorded in the `_meta.txt` (`grid = 561x561, dx=0.05`), so provenance is recoverable
after the fact, but the collision is real.

### The IC's own peak converges too, non-monotonically

| IC dx | 0.25 | 0.15 | 0.125 | 0.10 | 0.05 |
|---|---|---|---|---|---|
| T_max [GeV] | 0.7516 | 0.8016 | 0.8656 | 0.8539 | **0.8483** |

⚠ This is **not** a clean convergence sequence, and §6s overstated it as "still climbing". The
density→T map's reference (the 0–5% ensemble φ-average) is rebuilt at each spacing, so the map moves
with dx as well as the sampling. Taken together the values settle to ≈0.848 for dx ≤ 0.10, so
dx = 0.125 is within 2% and dx = 0.25 is 11% low. ε₂ and ε₃ are unaffected at any spacing.

### ⚠ `ic.nbad` is nonzero at fine solver resolution

Seeding the single-event IC reports nbad = 8 / 0 / 16 / 40 / 32 at N = 200 / 280 / 400 / 560 / 720 —
non-monotonic. **Harmless**: every cell ends with finite positive energy, charge is conserved to
2.7e-6, and every run is admissible. It is the documented α runaway in the cold tail (§6d), where a
finer grid samples more of the extreme tail and the fallback catches it. But G8 asserts
`ic.nbad == 0`, which holds only at the resolutions it runs (N = 150, 250) on the ensemble IC — the
assertion would not survive being applied to a single event at N ≥ 400.

### All four physical events at dx = 0.05

IC and solver both at dx = 0.05 (561² IC, N = 720 over ±18 fm), τ → 8, ~12 min each:

| event | ε₂ | ε₃ | ε_p | v₃ | ε_p/ε₂ | v₃/ε₃ | max\|u\| | min(P+Π) | ΔQ/Q |
|---|---|---|---|---|---|---|---|---|---|
| ev01 | 0.1588 | 0.0936 | 0.05490 | 0.08748 | 0.346 | 0.935 | 1.72 | +2.9e-2 | 2.7e-6 |
| ev02 | 0.0433 | 0.1143 | 0.03354 | 0.14011 | 0.775 | 1.226 | 1.74 | +3.1e-2 | 3.5e-6 |
| ev03 | 0.2039 | 0.1311 | 0.10581 | 0.03679 | 0.519 | 0.281 | 1.71 | +3.1e-2 | 3.9e-6 |
| ev04 | 0.0893 | 0.0815 | 0.07143 | 0.08497 | 0.800 | 1.043 | 1.63 | +3.1e-2 | 2.3e-6 |

All admissible: max|u| 1.63–1.74, min(P+Π) > 0, charge to ≤3.9e-6, max|π|/P ≈ 1.0.

⚠ The response ratios scatter far more than the ensemble's tight ε_p/ε₂ = 0.43–0.50 (§6k):
0.35–0.80 here, and v₃/ε₃ spans 0.28–1.23. ev03 is the extreme — the largest ε₂ *and* the largest
ε₃, but the **smallest** v₃. On a single event the harmonic planes need not align and the response
is not a scalar times ε_n, so per-event ratios are not the ensemble response coefficient. This is
the physics of event-by-event fluctuations, not a solver artefact — but it means a single event
cannot be used to read off a response.

---

## 6u. Nonlinear bulk (G0b), and the P9 19% decomposed

### G0b — bulk beyond the linear regime

The bulk sector's only quantitative check was gate Gs, which is *linear* (a 1e-4 perturbation about a
uniform background), and Gubser cannot help because it is conformal. **G0 never exercised bulk at
all.** `test_bjorken_bulk2d.jl` closes that: Bjorken flow reduces the solver's bulk sector to

    de/dτ = −(e + P + Π)/τ ,   dΠ/dτ = (−Π − ζ/τ)/τ_Π

(the code's law is τ_Π DΠ + Π = −ζθ with **no** δ_ΠΠ term — read off `dissipation2d.jl`, not
assumed), integrated by RK4 far below the solver's tolerance. Started at T₀ = 0.30 and run to τ = 6
so Bjorken cooling carries the system **through the ζ Lorentzian peak at T = 0.175** — a bulk test
that never enters the bulk regime is not one.

| ζ/s | T vs reference | Π vs reference | \|Π\|/P | x,y spread |
|---|---|---|---|---|
| 0.05 | 9.90e-5 | 5.20e-3 | 0.066 | 0.0 |
| 0.15 | 9.93e-5 | 7.51e-3 | 0.236 | 0.0 |
| 0.30 | 3.53e-5 | 1.57e-3 | **0.600** | 0.0 |

**Sub-percent at |Π|/P = 0.6**, and transverse uniformity is *exact* (0.0, not merely small).
Convergence in the timestep, ζ/s = 0.15:

| CFL | 0.20 | 0.10 | 0.05 | 0.025 |
|---|---|---|---|---|
| \|ΔT\|/T | 1.42e-4 | 4.92e-5 | 1.16e-5 | 2.17e-5 |
| \|ΔΠ\|/Π | 9.72e-3 | 5.00e-3 | 2.17e-3 | **9.34e-4** |

The reference calls the solver's own `bulk_coeffs_2d`, so this gate tests the **dynamics** — the
implicit relaxation, its back-reaction on the energy equation, the resulting entropy production —
not the coefficient formulas, which Gs already pins to ~1%. It also asserts dP/dμ = 0 (verified to
1e-12) since that is what makes T(e) a one-dimensional inversion.

### P9: the 19% is now decomposed, and only one third of it was mine

The decisive measurement is my Cooper–Frye against **Fluidum's own `spectra_internal`, on one and
the same surface**:

| | dN_π/dy |
|---|---|
| my Cooper–Frye | 1189.89 |
| Fluidum's | 1182.43 |
| **ratio** | **1.0063** |

**The two agree to 0.63%.** So the CF conventions — statistics, feed-down factor 2.0×2.5, phase
space, (2πħc)³ — are right, and the 19% is not there. (The sign of mine is negative: my surface
normal orientation is the opposite convention. Magnitudes are what is compared.)

That splits the gap three ways:

| piece | ratio | |
|---|---|---|
| CF conventions | 1.0063 | 0.6% — correct |
| my 2-D τ_fo(x,y) surface vs the 1-D contour | 0.914 | **8.6% — a defect of mine** |
| IC + solver | 0.883 | 11.7% — a genuine setup difference |

and 0.914 × 0.883 × 1.006 = 0.812, the observed ratio.

**🔴 The surface defect, fixed.** `pion_yield` skipped any cell whose neighbours had not frozen, to
avoid a NaN gradient. That discards the **outer rim of the surface**, which is exactly where dΣ is
largest (nearly parallel to the time axis). Replaced by one-sided differences at the rim: the yield
goes 1087.4 → **1171.3** at N = 200 and **1183.9** at N = 300, i.e. **−0.50%** against the contour,
from −8.6%.

**The remaining 11.7% is not an error.** `TemperatureCalibration.jl` runs Pb+Pb through
`:fluidum`, and `_run_fluidum` **floors the initial condition at T_fo** — the whole cold tail sits
*on* the isotherm, giving a materially larger fireball, and Fluidum's own tracker (not an isotherm
scan) defines the edge, because against a constant-T_fo tail the isotherm is not well defined. The
FiVo path floors far below T_fo. So my axisymmetric "control" was never the same physical setup as
the calibration. **A 2-D re-derivation of `Norm` would legitimately differ**, and the size of that
difference is the ~12% above, not 19%.

🔴 **2026-09-26 (CharmVsData): the single-valued surface itself loses 13–25 %, and it is wrong for flow.** `pion_yield`
integrates over τ_fo(x, y), the last downward crossing per cell. That surface cannot represent the isotherm where it
turns over in τ (the rim, and cells the expanding core re-heats). Cooper–Frye through the WHOLE isotherm, by the coarea
formula dΣ_μ = −∂_μT δ(T − T_fo) τ d³x on the stored (τ, x, y) grid (`Projects/CharmVsData/bulk2d_flow.jl`, converged in
the δ's width), on CharmVsData's 2+1D Pb+Pb bulks (this solver, `deltaShear_factor = 0`, no charge, the IC of
`build_ic2d_cent.jl`):
- yield, whole isotherm / single-valued: 1.1345 in 0–5 %, 1.2076 in 0–10 %, 1.2496 in 30–50 % — class-dependent, so
  single-valued RATIOS between classes are biased too;
- the 0–5 % whole-isotherm yield is **1339.19** (Boltzmann), the 1-D calibration's 1339.63 to 0.03 % — evidence that the
  ~12 % above is mostly this surface, not the setup (not proof: that IC is the aligned event average, not the 1-D profile);
- the thermal π v₂ at 1 GeV in 30–50 % is 0.058 on the single-valued surface and 0.148 through the whole isotherm (ALICE
  0.143): the single-valued rim puts 9 % of the pions at v₂ ≈ −0.4. Do not read flow off `pion_yield`'s surface.

⚠ **A τ-sampling bias remains in the absolute yield.** Refining dτ from 0.05 to 0.02 at N = 300
moves the yield 1183.9 → 1172.9 (−0.9%): a cell is recorded as frozen at the first *sampled* τ below
T_fo, so coarse sampling places the surface systematically late. The comparison above is at matched
dτ = 0.05 on both sides, so it is like-for-like; the dτ → 0 limit needs both refined together.

### Where the sectors stand now

| sector | best quantitative check | agreement |
|---|---|---|
| ideal | Bjorken, Gubser (2nd order), c_s | 1e-4 … 0.05% |
| shear | viscous Gubser (2nd order), π vs IS target, attenuation | 0.02% … 0.3% |
| **bulk** | **G0b nonlinear at \|Π\|/P = 0.6**, plus Gs attenuation | **0.09% … 0.75%** |
| charge | Fick on uniform T; 1-D limit exact | 2% |

⚠ **Charge is the one still standing where it was.** It has no analytic 2-D test *with flow*: the
Fick check is on a static uniform background (2%), and the 1-D reduction is exact but 1-D. The
concrete next step is Gubser advection — with κ = 0 the charge obeys ∂_μ(nu^μ) = 0 on a known
non-trivial 2-D flow, so n̂ ∝ 1/cosh²ρ is an exact reference for the transport at second order.

---

## 6v. G3g — charge transport on Gubser flow, and a charge sink in the vacuum cut

The charge sector's only quantitative checks were Fick diffusion on a **static uniform** background
(2%) and an exact but **one-dimensional** reduction. Neither exercised charge transport on a
non-trivial 2-D flow. `test_charge_gubser2d.jl` does.

### The exact statement

With κ = 0 the charge obeys ∂_μ(nu^μ) = 0. For ideal conformal flow the entropy obeys the same
equation and s = aT³, so **n/T³ is conserved exactly along the flow**. Seed it uniform and it must
stay uniform in space and constant in time, on a background reaching u^r ≈ 2 (v ≈ 0.89). That is
sharper than comparing n to a profile: a single number that must not move, with nothing to fit.

The seeding is closed form — for the Boltzmann tracer n(T,μ)/n(T,0) = e^α, so
**α = log(n_target / n(T, μ=0))**, needing no knowledge of A(T). Verified exact to 1e-12.

### Result, τ = 1 → 2

| N | dx | invariant (r≤2) | L2(n) (r≤2) | x↔y | ΔQ/Q |
|---|---|---|---|---|---|
| 100 | 0.280 | 8.967e-3 | 1.545e-2 | 7.3e-15 | 9.99e-5 |
| 200 | 0.140 | 3.436e-3 | 2.833e-3 | 9.2e-15 | 9.95e-5 |
| 400 | 0.070 | **1.905e-3** | **2.216e-3** | 1.1e-14 | 9.99e-5 |

**Sub-percent (0.19%) on the invariant**, x↔y at round-off. ⚠ **Not second order** — the invariant
converges at ~0.85 and L2 at ~0.35, toward a floor near 2e-3. The gate asserts a bound and continued
improvement rather than claiming an order it does not have. Why the charge advection is only ~first
order where T and u are second order is **not established** and is the obvious next question.

### 🔴 The vacuum cut is a charge sink

ΔQ/Q came out at **6.1e-3** and was independent of resolution *and* of box size (10 vs 14 fm) — which
rules out both discretisation and boundary outflow, and was what forced the question. Scanning the
cut, everything else fixed:

| T_vac_cut | 0.05 (production) | 0.02 | 0.01 | 0.005 |
|---|---|---|---|---|
| ΔQ/Q | **6.18e-3** | 4.01e-4 | 9.95e-5 | 9.95e-5 |
| core invariant | 3.436e-3 | 3.436e-3 | 3.436e-3 | 3.436e-3 |
| isotherm radius at τ=2 | **7.9 fm** | 15.4 fm | 25.7 fm | 43.2 fm |

Gubser's tail crosses T = 0.05 at r = 7.9 fm, **inside** the box, and every cell beyond is zeroed —
taking its charge. The loss falls 62× and saturates once the cut radius leaves the box, while the
core invariant does not move at all: the two effects separate cleanly, and the residual 1e-4 is
genuine outflow.

**Charge is lost wherever the fluid is colder than T_vac_cut.** On the production IC that is small
(ΔQ/Q ≈ 8e-6) only because its cold tail carries almost no charm — it is a property of how much
charge sits below the cut, not of the scheme. Worth stating before quoting charm conservation on a
configuration with a cold, charge-carrying tail.

### Sector status after this pass

| sector | best quantitative check | agreement |
|---|---|---|
| ideal | Bjorken, Gubser (2nd order), c_s | 1e-4 … 0.05% |
| shear | viscous Gubser (2nd order), π vs IS target, attenuation | 0.02% … 0.3% |
| bulk | **G0b nonlinear at \|Π\|/P = 0.6**, Gs attenuation | 0.09% … 0.75% |
| charge | **G3g advection on Gubser**, Fick on uniform T | **0.19%** … 2% |

All four are now sub-percent somewhere, and the charge sector has a 2-D test with flow for the first
time. What is still missing for charge: a test of **diffusion** on a flowing background — G3g has
κ = 0 by construction, because a non-zero κ destroys the exact solution (α = log(C T³/n(T,0)) is not
spatially uniform, so ∇α ≠ 0).

---

## 6w. Diffusion WITH flow — the configuration the charm actually lives in

G3g has κ = 0; the Fick test has κ > 0 but u = 0. The physical case has
T(x,y,τ), u^x, u^y and κ all non-zero at once, and nothing tested that.

### An exact statement is still available: uniformly boosted background

Uniform fields stay uniform (every ∂_i vanishes, so the Milne equations reduce to ODEs in τ), and
charm is a pure tracer with dP/dμ = 0, so a charge blob cannot back-react. The background is
therefore exact at any boost. Diffusion is a rest-frame process, and for the direction **transverse**
to the boost there is no length contraction either, so the lab-frame spreading rate is slowed by time
dilation alone:

    d⟨y²⟩/dτ_lab = 2 D_s / γ ,   and the RATIO to the unboosted run must be exactly 1/γ.

Nothing about D_s, the EOS or the units survives in that ratio. It isolates the LRF projection of
ν^i = −κ(∂_iα + u^i Dα) and the relativistic kinematics.

| u₀ | ⟨γ⟩ | d⟨y²⟩/dτ | measured ratio | 1/⟨γ⟩ | dev | ⟨1/γ⟩ | dev |
|---|---|---|---|---|---|---|---|
| 0.00 | 1.0000 | 0.156674 | — | — | — | — | — |
| 0.50 | 1.1245 | 0.139587 | 0.89094 | 0.88931 | +0.18% | 0.88932 | +0.18% |
| 1.00 | 1.4365 | 0.109572 | 0.69936 | 0.69614 | +0.46% | 0.69620 | +0.45% |
| 1.50 | 1.8446 | 0.085498 | 0.54570 | 0.54212 | +0.66% | 0.54223 | +0.64% |
| 2.00 | 2.2982 | 0.068696 | 0.43846 | 0.43513 | +0.77% | 0.43525 | +0.74% |

**Sub-percent up to u^x = 2, i.e. v = 0.87.** The diffusion current is correctly projected into the
local rest frame on a flowing background.

⚠ I predicted the small residual trend was Jensen bias from using 1/⟨γ⟩ where ⟨1/γ⟩ is correct. The
measurement **refutes that**: the two agree to 1e-4, because γ barely moves over the run at τ₀ = 60.
The residual 0.2–0.8%, growing with γ, is real and **unexplained**.

### 🔴 The full configuration is NOT sub-percent at production resolution

With T(x,y,τ), u^x, u^y and κ all on there is no exact solution — α is not spatially uniform, so
∇α ≠ 0 destroys any analytic ansatz. The available statement is self-convergence of the charm field
on the physical single event (τ → 6, sampled on a fixed 60² grid):

| | value |
|---|---|
| ‖n(150) − n(600)‖ / ‖n(600)‖ | 3.563e-2 |
| ‖n(300) − n(600)‖ / ‖n(600)‖ | **1.625e-2** |
| observed order | **1.13** |

**At the production N = 300 the charm field carries ~1.6% error, and it converges at first order** —
so sub-percent needs N ≳ 600, not 300. Charge conservation is fine throughout (ΔQ/Q = 1.1e-5 →
4.5e-6); it is the *shape* of n that is only first-order accurate.

### The blocker, stated plainly

> 🔴 **RETRACTED 2026-09-02 — see §6x.** There is no charge-specific first-order problem. The G3g
> order of 0.85 was **my reference being inexact** (the charge back-reacts through P_hq = nT in
> `ConformalHQEOS`), and the full-physics order of 1.13 is a property of the **initial condition**:
> the temperature field self-converges at 1.09 on the very same runs. Kept in place, dated.

Charge transport converges at ~first order in **two independent tests** — the G3g invariant at order
0.85 with κ = 0 on Gubser, and the full-physics charm field at 1.13 — while T and u converge at 2.00
in the very same runs. The cause is **not identified**. It is not the diffusion-current advection
(G3g has κ = 0), not charge conservation (exact to 1e-5), and not the vacuum ramp (the G3g core is
far above it).

Until that is found, the honest position is: **the bulk fields are second-order and sub-percent; the
charm field is first-order and ~1.6% at production resolution.** Anything quoted from n(x,y) inherits
that, and running at N = 600 buys a factor of two rather than the factor of four a second-order
scheme would give.

---

## 6x. ⛔ The charge sector is second order after all — two retractions

§6v and §6w both concluded that charge transport converges at ~first order while T and u reach
second, and called it the blocker for sub-percent charm. **Both were wrong, for different reasons.**

### G3g: my reference was not a solution

`ConformalHQEOS`'s heavy-quark sector is a Boltzmann gas with **P_hq = n T**, so — unlike
`LatticeHRGEOS`, where dP/dμ = 0 *exactly* — the charge contributes to the pressure. At the amplitude
G3g used (n = 1 at the centre) that is 0.8% of P, the flow is therefore **not** the ideal conformal
Gubser solution, and n/T³ is not exactly conserved. Scaling the amplitude down:

| n(centre) | P_hq/P | invariant N=200 | N=400 | order |
|---|---|---|---|---|
| 1.0 | 8.04e-3 | 3.44e-3 | 1.91e-3 | 0.85 |
| 0.1 | 8.10e-4 | 2.16e-3 | 6.46e-4 | 1.74 |
| 0.01 | 8.11e-5 | 2.03e-3 | 5.20e-4 | **1.97** |
| 0.001 | 8.11e-6 | 2.02e-3 | 5.08e-4 | **1.99** |

**The order goes to 2 as the back-reaction goes to zero.** The transport was always second order; the
reference was wrong. G3g now runs at n(centre) = 0.01, where the tracer approximation holds to 8e-5,
and asserts second order. The transport accuracy is independent of the amplitude — it is linear in n.

The clue was there in the code all along: `primrec2d.jl` says the staged fallback is "EXACT rather
than an approximation **for LatticeHRGEOS**", because dP/dμ = 0 there. G3g uses the conformal EOS.

### The full physics: it is the initial condition, not the charge

The self-convergence of the charm field on the physical fluctuating event gave order 1.13. The
control I should have run at the same time — the **temperature** field, from the very same runs:

| | ‖·(150) − ·(600)‖ | ‖·(300) − ·(600)‖ | order |
|---|---|---|---|
| charm n | 3.563e-2 | 1.625e-2 | **1.13** |
| temperature T | 2.120e-2 | 9.989e-3 | **1.09** |

**T converges at the same order as n.** So the ~first-order behaviour belongs to the initial
condition, not to the charge sector: a single fluctuating event is covered in sharp extrema, and a
TVD limiter drops to first order at every one of them. That is correct behaviour for the scheme, not
a defect — and it applies equally to the bulk fields.

### What this actually means for accuracy

* **On smooth problems the charge sector is second order and sub-percent** — 5.1e-4 at N = 400 on
  Gubser, and the LRF projection with flow is good to 0.2–0.7% up to v = 0.87 (§6w).
* **On a single fluctuating event, everything is ~first order** and at N = 300 the fields carry
  1.0% (T) and 1.6% (n) of their own norms. Sub-percent there needs a finer grid, and it buys a
  factor of two per halving rather than four — for the temperature just as much as for the charm.

That is a statement about resolving a lumpy initial condition, which is physics, not a solver
deficiency. Nothing here is charge-specific, and the "blocker" of §6w does not exist.


---

## 6aa. Gk — the charge DISPERSION RELATION, and where the hydrodynamic branch ends

`Gs` measures the sound dispersion; nothing measured the charge sector's. `test_charge_dispersion2d.jl`
does, and it is the first measurement anywhere in the repo of the object the programme is organised
around: the **gap between the hydrodynamic and the transient mode**, and the wavenumber at which it
closes.

### Why this is sharper than the sound gate

The charm is a tracer. `eos_Pne` returns `e` and `P` **independent of α** (measured: `de/dα` and
`dP/dα` both `0.000e+00` over α = −6 … +1) and `dP/dμ = 0`, so a fugacity perturbation cannot push
the fluid back. The linearised system therefore closes in two variables with **no eigenvector
subtlety in the T/u sector at all** — the thing Gs had to fight for a whole session:

```
    ∂_τ φ + (1/n) ∂_x ν = 0                 φ = δn/n
    τ_n ∂_τ ν + ν = −D_s n ∂_x φ            D_s = κ/n = (D_sT/T)/fmGeV
```

and `dln n/dα = 1.000000000000` exactly for the Boltzmann tracer, so seeding α seeds φ one-for-one.
One Fourier mode gives

```
    τ_n ω² + i ω − D_s k² = 0        ω = [ −i ± √(4 τ_n D_s k² − 1) ] / (2 τ_n)
```

* **`4 τ_n D_s k² < 1`** — two purely decaying modes: hydrodynamic at `→ D_s k²` (Fick) and transient
  at `→ 1/τ_n`. A gradient expansion means something here.
* **`4 τ_n D_s k² > 1`** — the roots **collide** and leave the imaginary axis as a complex pair,
  `ω = ±Ω − i/(2τ_n)`. There is no diffusive branch any more: charge perturbations **propagate**, and
  are damped at `1/(2τ_n)` *regardless of k*. The spectral gap has closed.

The collision is at **`k_* = 1/(2√(D_s τ_n))`**, and locating it is the point of the gate. Every
reference number is built from the solver's own `diff_coeffs_2d`, exactly as G0b builds its reference
from `bulk_coeffs_2d`, so what is under test is the *dynamics* — implicit relaxation, flux coupling,
splitting — not the coefficient formulas, which G3a pins to round-off.

### What it measures

🔑 **`tauN_coeff` is DERIVED, never a literal.** Every regime here is defined by `k/k_*`, and
`k_* = 1/(2√(D_s τ_n))`, so pinning the coefficient to a number pins the regimes to whatever `τ_n`
happens to evaluate to. Not hypothetical: the D8 fix below moved `τ_n` by 6× and slid Gk-a's two
harmonics clean off the overdamped branch. `tauD_for_kstar` inverts `τ_n = 1/(4 D_s k_target²)`
instead, so the gate is immune to the next change in `τ_n`'s definition.

Gate `Gk`, 6 testsets, **N = 192 over a 12 fm periodic box, uniform background at rest**, T = 0.35,
alpha = -2 (n = 4.9e-2, i.e. 25x the vacuum ramp's `n_hi`, so the ramp is inert and the gate asserts
that), tau0 = 3200 so the Bjorken drift is frozen. The mode is seeded as the **exact eigenvector**,
`nu_c = -i D_s n k A/(1 - i w tau_n)` -- Gs's header records what seeding `nu = 0` costs, and the
half-window split is reported on every run as the diagnostic that it worked (measured 0.0005-0.0028
throughout).

**Gk-a, the hydrodynamic branch** -- and the comparison is not merely "a diffusion constant": the IS
slow root decays FASTER than Fick by `2[1-sqrt(1-x)]/x` with `x = (k/k_*)^2`, a k-dependence fixed
entirely by the relaxation.

| k/k_* | gamma measured | reference | ratio | gamma/(D_s k^2) | Fick+IS predicts | dev |
|---|---|---|---|---|---|---|
| 0.400 | 0.121005 | 0.120975 | **1.00025** | 1.0438 | 1.0436 | **+0.03%** |
| 0.800 | 0.578723 | 0.579625 | 0.99844 | 1.2481 | 1.2500 | **-0.16%** |

`Re w` = 2.3e-15 and 6.6e-12: an overdamped mode does not oscillate, to round-off. ⚠ The tolerance is
2% and not tighter **on purpose**: `gamma_slow` has a square-root branch point at `k_*`, so
`(d gamma/gamma)/(d D/D) = x/(2 sqrt(1-x)[1-sqrt(1-x)])` is 1.0 at k/k_* = 0.48 but **2.4** at 0.97.
The second row is worse for that reason, not because the solver is.

**Gk-b, the propagating branch.** `Omega` to 1.4-1.5%, and then the signature:

| k/k_* | Omega meas | ref | gamma | floor 1/(2 tau_n) | excess |
|---|---|---|---|---|---|
| 1.429 | 0.45455 | 0.46361 | 0.45941 | 0.45443 | 0.0728 dx k^2 |
| 2.143 | 0.84706 | 0.86123 | 0.47146 | 0.45443 | 0.1105 dx k^2 |

**k x1.5 gives Omega x1.864 and gamma x1.026, where a diffusive mode would give x2.250.** The damping
is asserted as a BAND, `1/(2 tau_n) <= gamma <= 1/(2 tau_n) + C dx k^2`, because the scheme's
numerical diffusion is additive and positive (next section); asserting a bare ratio would be
asserting that a first-order scheme has no first-order error.

**Gk-c, the collision.** Six harmonics across `k_*`:

| m | k [1/fm] | k/k_* | Re w | Im w | |
|---|---|---|---|---|---|
| 1 | 0.5236 | 0.714 | **0.00000** | -0.13583 | overdamped |
| 2 | 1.0472 | 1.429 | 0.45452 | -0.45961 | PROPAGATING |
| 3 | 1.5708 | 2.143 | 0.84641 | -0.47150 | PROPAGATING |
| 4 | 2.0944 | 2.857 | 1.19606 | -0.48847 | PROPAGATING |
| 5 | 2.6180 | 3.571 | 1.53217 | -0.50993 | PROPAGATING |
| 6 | 3.1416 | 4.286 | 1.86159 | -0.53604 | PROPAGATING |

**Transition bracketed in (0.5236, 1.0472); predicted `k_*` = 0.7330.** Read down the `Im w` column:
k grows **6x** and the damping moves 0.136 -> 0.536, where a diffusive mode would move **36x**.

**Gk-d, the control -- and it is the point of the file.** An oscillation appearing in a diffusion
solver is exactly what a dispersive numerical artifact looks like. Same k = pi/fm, same D_s, same
grid, same scheme; only `tau_n`, over 200x:

| tau_n [fm] | k/k_* | Re w | gamma | gamma/(D_s k^2) |
|---|---|---|---|---|
| 1.1003 | 4.286 | 1.86171 | 0.53508 | 0.1282 |
| 0.2751 | 2.143 | **3.35750** | 1.84812 | 0.4428 |
| 0.0028 | 0.214 | **0** | 4.35114 | **1.0426** vs Fick+IS 1.0118 |

As `tau_n -> 0` the branch point moves out past k, the oscillation vanishes and **Fick is recovered
to 3.05%**. Note `Re w` is **non-monotone** -- it RISES from 1.86 to 3.36 as `tau_n` falls, because
`Omega = sqrt(4 tau_n D k^2 - 1)/(2 tau_n)`, and only then collapses. A numerical artifact does not
do that. 🔑 The window has to follow the mode: at `tau_n -> 0` the rate is 4.5/fm, an e-fold in
0.22 fm, and the 20 fm window I first used measured nothing but the noise floor.

### What this says about a fireball — the reason to have built it

`k_*` is a property of the medium, not of the box. With the const-law `D_sT` = 0.7458 and the
solver's `tau_n` **as it now stands** (post-D8 fix — before it, every `k_*` here was a factor
√6 = 2.45 too large):

| T [GeV] | tau_n [fm] | D_s [fm] | k_* [1/fm] | **lambda_* [fm]** | v_sig/c |
|---|---|---|---|---|---|
| 0.500 | 1.754 | 0.2943 | 0.6959 | **9.0** | 0.410 |
| 0.400 | 2.442 | 0.3679 | 0.5275 | **11.9** | 0.388 |
| 0.300 | 3.831 | 0.4906 | 0.3647 | **17.2** | 0.358 |
| 0.250 | 5.160 | 0.5887 | 0.2869 | **21.9** | 0.338 |
| 0.200 | 7.520 | 0.7358 | 0.2126 | **29.6** | 0.313 |
| 0.175 | 9.475 | 0.8410 | 0.1771 | **35.5** | 0.298 |
| 0.156 | 11.595 | 0.9434 | 0.1512 | **41.6** | 0.285 |

Structures **shorter** than `lambda_*` propagate; longer ones diffuse. A fireball's longest available
mode is ~2R, i.e. 10-14 fm for Pb+Pb. So:

* at the **initial** core temperature, `lambda_*` = 9 fm — the fireball-scale mode is (just) diffusive
  and everything at hot-spot scale is already propagating;
* by **freeze-out**, `lambda_*` = 42 fm — **every scale the geometry contains is on the propagating
  side**, and the hydrodynamic diffusive branch of the charm sector does not exist there at all.

⇒ **`lambda_*` sweeps outward past every scale in the problem as the medium cools**, and it does so
right through the temperatures where the freeze-out surface lives. If that survives contact with a
real expanding background, it is a *structural* reason no first-order closure can work on `nu` at
freeze-out — stronger and more general than "tau_n is comparable to the lifetime", and it would
reframe `LangevinPaperOO`'s negative result rather than merely restating it.

⚠ **Stated as a hypothesis, not a result.** This is linearised, constant-coefficient, static-background
mode analysis; the fireball expands, the coefficients move with T along every worldline, and the
whole treatment assumes `omega tau_background >> 1`. What Gk establishes is that the SOLVER carries
the mode structure faithfully — which is what makes the fireball measurement worth doing next. The
O+O paper's own quoted `tau_n` = 9.167 fm/c on its freeze-out isotherm sits inside this table
(between the T = 0.175 and T = 0.156 rows), so the two are on the same convention.

### 🔴 Where the error lives: first order in dx, and ONLY above k_*

On the propagating branch the exact damping is **k-independent**, so every bit of excess is the
scheme's, with an exact answer to subtract. That makes this the cleanest measurement in the ladder of
the charge row's numerical diffusion: one number, `D_num = (γ − 1/(2τ_n))/k²`.

| N | dx [fm] | gamma | excess | `D_num` | as dx | as % of D_s |
|---|---|---|---|---|---|---|
| 96 | 0.12500 | 0.522965 | 0.068539 | 1.563e-2 | 0.1250 dx | 3.70% |
| 192 | 0.06250 | 0.487815 | 0.033390 | 7.612e-3 | 0.1218 dx | 1.80% |
| 384 | 0.03125 | 0.470731 | 0.016305 | 3.717e-3 | 0.1189 dx | 0.88% |

**Observed order in dx: 1.04, 1.03.** And on the OVERDAMPED branch, same scan, there is no floor at
all -- the deviation is ~30x smaller and **changes sign** (-0.1011% / -0.0049% / +0.0362%), so it is
not a diffusion floor but two small errors of opposite sign. It is also not the timestep: halving
`dtau` moves gamma by 3.41e-3 where halving `dx` moved it by 3.52e-2, **10x**.

⚠ **Written against §6w, and §6x retracted §6w while this was being measured.** §6x shows that
G3g's 0.85 was a bad *reference* (`ConformalHQEOS` has `P_hq = nT`, so the charm back-reacts) and
that the lumpy-event 1.13 simply matches T's own 1.09 (a TVD limiter drops to first order at sharp
extrema, for every field). Both retractions stand. **This measurement is not covered by either of
them**, and the two results are not in conflict — they are about *different fluxes*:

| | flux | built from | order |
|---|---|---|---|
| §6x (G3g, κ = 0) | `n u^x`, advective | **reconstructed** primitives | **2** |
| Gk (propagating branch) | `ν^x`, diffusive | **cell-centred** ν | **1** |

🔑 **G3g has κ = 0 by construction, so it never exercises the ν flux at all.** Gk is the first test
that does, and it is immune to both of §6x's explanations by construction: it runs on
`LatticeHRGEOS`, where `de/dα = dP/dα = 0.000e+00` *exactly* (Gk-0 asserts it), so there is no
back-reaction; and it is a single smooth sinusoid at amplitude 1e-3 on a uniform background, not a
lumpy event. The decisive discriminator against a limiter explanation is already in the scan above:
**the same smooth mode, on the same grid, at the same amplitude, shows the floor above `k_*` and not
below it** — a limiter clipping smooth extrema would clip both branches identically.

So the mechanism:

> the floor is **absent on the overdamped branch and present above `k_*`**, and what changes between
> them is whether `ν` **carries** the mode or is slaved to `−D_s n ∂_xα`. `rhs2d.jl:269` states that
> the dissipative dofs — `ν` among them — are taken **cell-centred** at the faces rather than
> reconstructed, so the flux they carry is first-order accurate where the ideal ones are second.

That is a **suspect, not a verdict**, but §6x sharpens it rather than weakening it: with the
advective charge flux now shown to be second order, `ν` is the one charge flux left that is not, and
it is the one the code says is not reconstructed. The decisive test is to reconstruct `ν` and watch
part (i) go second order while part (ii) barely moves. **Not done** — and it is worth someone's hour,
because unlike the two retracted measurements this one has an exact reference to subtract
(`1/(2τ_n)`, k-independent) and therefore no reference error to hide in.

### 🔴🔴 D8 — `τ_n` in the charge sector is a factor `g_hq = 6` short

Gk needed an independent handle on `τ_n`, and G3a cannot provide one: it checks `transport2d.jl`
against `src/dissipation.jl`, **the file it was copied from**, so it pins the duplication and can
never see an error the two share. (the project notes' "a gate checking a copy of the formula under test",
again.) Written out from Bessel functions instead — `τ_n` is a *ratio of equilibrium moments*,
`τ_n = D_s z K₃/K₂`, in which the degeneracy must cancel — the solver comes out short by **exactly
6.0000 at every temperature**:

| T [GeV] | solver `τ_n` [fm] | bare `D_s z K₃/K₂` [fm] | ratio |
|---|---|---|---|
| 0.500 | 0.29230 | 1.75379 | **6.0000** |
| 0.300 | 0.63848 | 3.83086 | **6.0000** |
| 0.200 | 1.25329 | 7.51976 | **6.0000** |
| 0.156 | 1.93256 | 11.59539 | **6.0000** |

**This is not a new number — it is a known bug that three modules were fixed for and this one was
not.** `README.md` ("τ_n is bare") records `39da649` (2026-07-16, `main2.jl::diff_tauN_bg`) and
`c4fe4a0` (`main2IS2.jl`) removing "a spurious `1/g_hq` that made τ_n **6× too small** and the
diffusion signal speed **superluminal above T ≈ 0.48 GeV**". `main2IS2.jl:607` says in as many words
that it "is a separate module and was missed in that pass".

The fix is one token. `main2.jl:233`:

```julia
tauq = eos.g_hq * (DsT / (96.0 * π^2 * Tm^3)) * m^5 * ex * (2.0*b1 - 3.0*b3 + b5)
```

`src/dissipation.jl:98` is otherwise the same function **without** `eos.g_hq *`, and
`src2d/transport2d.jl:41` copied it verbatim. Note also that the **generic** method of that same
function computes the ratio bare, so the two methods of `_diff_tauN_impl` disagree by 6× depending on
which EOS type is passed in — `LatticeHRGEOS` (production) gets the short one.

**Independent confirmation, from the symptom the README names.** The propagating branch's asymptotic
front speed is `Ω/k → √(D_s/τ_n)`, which is `D_sT`-independent (both scale with it). With the
solver's `τ_n`:

| T [GeV] | 0.156 | 0.300 | 0.500 | 0.5814 |
|---|---|---|---|---|
| `v_sig` (solver τ_n) | 0.699 | 0.877 | **1.003** | **1.036** |
| `v_sig` (bare τ_n) | 0.285 | 0.358 | 0.410 | 0.423 |

It crosses `c` at **T = 0.4924 GeV**, reproducing the README's "above T ≈ 0.48 GeV" to the digit —
so this is the same defect, not a lookalike. ⚠ **The production 2-D IC peaks at T_max = 0.5814 GeV**,
so every 2-D production run starts with a **superluminal charge sector in the fireball core**, and so
does every 1-D `main.jl` bulk+charge run. `main2IS2.jl` has a guard for exactly this
(`FIVO_IS2_CAUSAL_COEFF`, `τ_n ← max(τ_n, κ/χ)`, documented as "never binds for bare τ_n"); the 2-D
model has neither the fix nor the guard.

**✅ FIXED 2026-09-02, same session, on operator instruction** ("as in the fivo and fluidum we fixed
the convention there"). `eos.g_hq *` added to `src/dissipation.jl` and `src2d/transport2d.jl`
**together**, so G3a's bit-identity between the 1-D original and the 2-D copy still holds (re-run:
`tau_n 0.000e+00`, `normalization 0.000e+00`). After the fix:

| | before | after |
|---|---|---|
| `tau_n` vs the closed form `D_s z K3/K2` | **6.0000x short** at every T | **1.000000000000000**, worst departure **2.2e-16** |
| `v_sig` at T = 0.156 / 0.300 / 0.500 / 0.5814 | 0.699 / 0.877 / **1.003** / **1.036** | 0.285 / 0.358 / 0.410 / **0.423** — subluminal everywhere |
| `tau_n` at T_fo = 0.156 | 1.933 fm | **11.595 fm** |

The Gk-0 assertion that found it was `@test_broken` for exactly one session and is a live `@test`
now (**worst departure 0.0000, exact**); it is what stops the 6x coming back, and unlike G3a it
compares against a closed form rather than against a copy. Full gate after the fix and the
retarget: **41/41, exit 0, 8m31s.**

⚠ **This moves numbers, and the retraction above stays in place, dated, rather than being edited
away.** Everything that has ever read `alpha` or `nu` from a `main.jl`-family run was computed with a
`tau_n` six times too short. The bulk is safe (measured below); the charge sector is not.

#### Blast radius — bounded by measurement, not by argument

The affected path is `main.jl`'s charge sector and its 2-D mirror. It is **not** a dead path:
`LangevinPaperOO/generate_physical_background_fivo.jl:52` runs it with `OO_BG_DIFF` defaulting to
**on**. So the question is what a 6x change in `tau_n` actually moves. Measured directly — the same
run twice, `tauN_coeff` 1 vs 6, everything else fixed (`scratch/blast.jl`, 2-D Gaussian IC, all
sectors, tau = 0.4 -> 4, 132 steps both):

| field | change |
|---|---|
| `T` | **1.95e-7** |
| `u^x` | **8.18e-7** |
| `tau J^tau` (charge density) | **13.6%** |
| `nu^x` (the current) | **135%** |

So the bulk is decoupled to ~1e-6 — as the tracer structure requires, since `e` and `P` carry no
alpha — but **not bitwise**, because the coupled 4-row Newton shares a line search and convergence
test across all four rows, so the iterate path differs at round-off and 132 steps amplify it. Far
below any physics tolerance.

=> **T and u from any `main.jl`-family run are safe. The charge density and the current from one are
not.** `main2IS2.jl` — the IS2 charm sector that `LangevinPaper1`, `LangevinPaperOO` and
`AttractorHydro` take their currents from — is on the bare (correct) convention, so the first
expectation is that no published charm current moves. ⚠ **That expectation is not a check.** Which
products read a `main.jl`-family `alpha` or `nu` has not been established, and **now that the fix is
in, doing so is the open item** — any such product is stale against the corrected `tau_n`, and
legitimately so: this is a physics change, not an equivalent refactor, so it must NOT be attested as
one in `dpm_resolve.jl::_EQUIV_COMMITS`.

---

## 6y. Two fixes: one worked, one only partly

### ✅ `run_sim_2d!` now reports min(P+Π)

A negative total pressure was the failure mode that could hide. The bulk regulator caps Π against the
pressure **at relaxation time**, and if P then falls ~10% before the next step, P + Π goes negative
with nothing reporting it — measured on 60% multiplicative noise and 1.3 GeV hot spots, min(P+Π)
reached −4.0e-2 and −2.9e-2 while `ok` stayed `true` (§6r). `run_sim_2d!` now returns `minPtot`
alongside `maxu` and `dQ`, so a caller can see it without instrumenting the solver. Additive to the
NamedTuple; existing callers are unaffected.

### ⚠ The freeze-out τ-sampling bias: reduced, not removed

`freeze_surface` recorded the freeze-out time as the first *sampled* τ below T_fo, which places the
surface systematically late by up to dτ. It now interpolates the crossing linearly between the
bracketing samples. That is unambiguously more correct — and it moved the dτ = 0.05 yield by −0.25%
(1183.94 → 1180.96), removing part of a quantisation that also made the ∂τ_fo gradients a staircase.

**But it did not remove the dτ dependence**, which is the honest result:

| dτ | 0.05 | 0.02 |
|---|---|---|
| dN_π/dy | 1180.96 | 1172.02 |
| change | — | **−0.76%** (was −0.90% before the fix) |

So ~0.8% of dτ sensitivity survives and is **unexplained**. Candidates not yet separated: the
freeze-out velocity is still recorded at the sample rather than interpolated; and the re-heating
bookkeeping (a cell that dips below T_fo and comes back has its τ_fo reset) is itself dτ-dependent,
with 335–405 such cells per run. Until it is understood, **absolute yields carry a ~1% systematic
from the surface construction alone**, on top of everything in §6u.

### Not attempted

P9's remaining 11.7% — the IC-convention difference against the Fluidum calibration — is understood
(§6u) but a 2-D re-derivation of `Norm` has not been run. The script to do it exists
(`p9_norm.jl` in the session scratch): scale the calibrated T(r) by f, bisect on the 2-D
Cooper-Frye yield to land on 1340, and report the implied entropy normalisation. It needs ~6 full
surface runs. That, and the unexplained residuals above, are what stand between the current state and
a defensible absolute yield.

---

## 6z. ⛔ Correction to §6y — the freeze-out surface IS converged in dτ

§6y reported that interpolating the freeze-out crossing "did not remove the dτ dependence", on the
strength of **two** points: dτ = 0.05 → 0.02 moved the yield −0.76%. The third point arrived after
that was written and changes the reading:

| dτ | dN_π/dy | vs dτ = 0.01 |
|---|---|---|
| 0.050 | 1180.96 | **+0.69%** |
| 0.020 | 1172.02 | −0.07% |
| 0.010 | 1172.83 | — |

**dτ = 0.02 and 0.01 agree to 0.07%.** The series is converged; what the two-point comparison showed
was not a surviving bias but the distance of the *coarse* sample from the converged value. With the
crossing interpolated, **dτ ≤ 0.02 gives a converged surface yield**, and dτ = 0.05 carries +0.69%.

So the correct statement is: the surface construction contributes **~0.1%**, not the ~1% claimed in
§6y — provided dτ ≤ 0.02 is used. `freeze_surface`'s default is dτ = 0.05, which is the setting that
carries the +0.7%.

⚠ Two-point convergence claims are worth exactly what this one was: I asserted an unexplained
residual from a difference, where a third point showed the difference *was* the convergence.


---

## 6ab. 🔴 D9 — the D8 fix breaks the 2-D charge sector: the guards were calibrated on the bug

§6aa closed D8: `τ_n` was short by `g_hq = 6` and is now correct. This section records what that cost,
because it is substantial and it is **not** a reason to undo the fix.

### The split is clean, and it is the whole scoping argument

| suite | with the corrected `τ_n` |
|---|---|
| **1-D `test/runtests.jl`** (the production path, `src/`) | **PASSES — exit 0, zero failures**, charm-solver gates 9/9 |
| **2-D ladder** (`src2d/`) | **13/18** |

Everything published runs through `src/`. The 2-D solver is a development instrument that nothing
ships yet. So the correct physics is in the path that matters and the breakage is in the one that
does not — which is why the fix stays.

### What fails, and it is NOT only the fluctuating IC

⚠ My first scoping guess — "this only bites on lumpy events" — was **wrong**, and I said it before I
had the failure list. The smooth production gates fail too.

| gate | verdict | detail |
|---|---|---|
| G0, G0b, G1, G1v, Gs, G2, G3, G3g, **Gk**, G4 | PASS | every analytic and smooth-reference gate |
| **G5** production IC, all sectors | **FAIL** | primfail 6836 / 12978 (was **40**); **x↔y = 1.44e-01 at N=300** (was 6.6e-13); max\|π\|/P above T_fo **5.96** (was 0.20–0.34) |
| **G6** elliptic IC | **FAIL** | primfail 5520; reflection above T_fo fails |
| **G7** dissipative vs 1-D | **FAIL** | core `ν^r` **0.0658** vs a 0.04 bound (was 1.5e-2) |
| **G8** un-averaged production IC | **FAIL** | primfail 19733 (bound 10000); dQ 1.166e-4 (bound 1e-4, marginal) |
| **G9** single fluctuating event | **FAIL** | primfail 63462; the shear regulator stops being inert, dv₂ 4.1e-6 → **2.2e-3** |

🔴 **G5's `x↔y = 0.144` on an azimuthally symmetric IC is D6 returning** — the exact failure the
density-gated vacuum ramp was built to close (§6e).

### The mechanism, measured

Attribution is clean: reverting the single token `eos.g_hq *` and re-running G9 gives **23/23 pass**
with `dv₂ = 4.06e-06`, reproducing the recorded values to the digit. It is this change, not the
concurrent `main2D.jl`/`freezeout2d.jl` work in the same commit.

`ev02`, N = 200, τ = 0.4 → 4, everything else fixed. `tauN_coeff = 1/6` reproduces the OLD `τ_n`
exactly without touching `src/`:

| case | primfail | dQ | **max\|ν\|/n above T_fo** |
|---|---|---|---|
| old `τ_n`, no clip (the shipped baseline) | 6591 | 1.9e-05 | **0.2097** |
| old `τ_n` + `nu_clip` 0.3 | 5640 | 5.8e-06 | 0.2087 |
| **corrected `τ_n`, no clip (current)** | **16498** | 4.2e-04 | **1.1715** |
| corrected + `nu_clip` 1.0 | 10557 | 3.5e-04 | 1.1717 |
| corrected + `nu_clip` 0.3 (the 1-D production value) | 8624 | 1.1e-04 | 0.9074 |
| corrected + `nu_clip` 0.1 | 3392 | 6.4e-07 | 0.1563 |

⇒ **the diffusion current now exceeds the charge density it perturbs, above freeze-out.** With
`τ_n` six times longer `ν` can no longer track `ν_NS` on a moving background; it retains values from
earlier, steeper configurations while `n` moves on. The charge row `n u^τ + ν^τ = D` is nearly
degenerate once `|ν|/n` is large (§6e measured 418 in the tail), so the recovery fails in bulk and
the discarded hydro block does the rest — D6 and D7, exactly.

🔑 **The guards were calibrated against the bug.** The vacuum ramp, the staged fallback and the
admissibility bound were all tuned when `ν` tracked `ν_NS` closely, because `τ_n` was 6× too short.
They are not sufficient at the correct relaxation time.

### ⛔ Why `nu_clip_factor` is NOT the answer, despite the last row

`nu_clip = 0.1` beats the shipped baseline on every column — a third of the primfails, charge
conservation 30× better. **Adopt it and you are imposing the answer, not measuring it**: it clips
`|ν|/n` to 0.156, *below* the old **unclipped** 0.210, so it binds on the very quantity the charge
sector exists to report. `pi_clip_factor`'s licence was that its inertness was MEASURED on the smooth
IC (Δv₂ = 4.1e-6, §6j); a regulator that binds on the reported quantity has no such licence. Also
note `nu_clip = 1.0` is nearly useless here (1.1717 vs 1.1715): the cap is `f·n·u^τ`, and `u^τ > 1.17`
wherever the excursion lives.

### ✅ FIXED — the ramp killed the DRIVE but not the STATE

The defect, once localised, is one line. `vacuum_weight_2d` was applied to `ν_NS` only:

```julia
nsx *= wv; nsy *= wv        # ramp the drive out through the tail
```

That is sufficient **only while `τ_n` is short**, because then killing the drive kills the current
within a step. At the corrected `τ_n` it does not: the `ν` made earlier in the fluid is *frozen* into
the tail while `n` collapses around it, `|ν|/n` diverges and the charge row goes degenerate. The ramp
was, literally, calibrated on the bug.

**Fix: ramp the relaxation TIME by the same weight**, `τ_eff = wv·τ_n`
(`dissipation2d.jl`, behind `vacuum_ramp_relax`, default on). Then the tail relaxes toward `wv·ν_NS`
*fast* instead of freezing, and the deep-vacuum limit is `ν → 0` in one step.

Isolation first (G5's exact configuration, N = 300, production IC, bare — no `pi_clip`):

| case | primfail | max\|u\| | max\|π\|/P | x↔y |
|---|---|---|---|---|
| old `τ_n` | 0 | 0.900 | 0.340 | 7e-14 |
| corrected `τ_n` | **12292** | 1.730 | 0.391 | 1e-13 |
| corrected, **diffusion OFF** | **0** | 0.900 | 0.340 | 4e-14 |
| **corrected + the fix** | **0** | **0.900** | **0.340** | 1e-13 |

⇒ the charge sector was unambiguously the source, and the fix returns every bulk field to the
baseline **exactly** while leaving the physics changed where it should be (`max|ν|/n` above T_fo
0.087 → 0.184 — larger with the longer `τ_n`, and still < 1).

### ⚠ It is NOT inert, and my first claim that it was is retracted

I wrote in the code that the fix was "bitwise identical wherever the fluid is". **False.** The ramp
band reaches *above* freeze-out: on the production IC at N = 300 the minimum `wv` over cells with
`T > T_fo` is **0.22** (0.41 at the old `τ_n`). 🪤 My first instrument said otherwise because it
computed `min(wv)` *inside* the `wv == 1` branch — circular, and the same family as the "gate checking
a copy of the formula under test" trap. The number above is from the corrected instrument.

What is defensible instead:

| | |
|---|---|
| it does not move the **fixed point** | both variants relax toward the same `wv·ν_NS`; only the rate differs. A clip moves the answer; this moves the rate — that is the whole difference from the `nu_clip` option declined above |
| in the regime where the solver was **healthy** (old `τ_n`, primfail 0 both ways) | A/B is T **1.5e-6**, n **1.4e-4**, ν **2.4e-3** — changes no conclusion there |
| at the corrected `τ_n` | it is the difference between a run that works and one that fails in 12292 cells |

🔑 The 1-D solver has **no vacuum ramp at all** (`grep vacuum_n_lo src/ main.jl` is empty) — it is a
2-D-only device built for D6 — so there is no 1-D counterpart to this defect, which is why
`test/runtests.jl` passed throughout.

📌 There is a physics reading of `|ν|/n > 1` that is not merely numerical, and §6aa is where it comes
from: a first-order current larger than the density it perturbs is outside its own domain, which is
the position-space face of the same statement Gk makes in k-space. Worth keeping in view, but the
gates above are a solver problem first.

### Ladder after the fix: 13/18 → **18/18**

G5, G6 and G8 go green on the D9 fix alone. G7 and G9 needed one more step each, and **both residuals
were D8's, not D9's** — measured three-way on the ensemble IC (N=200, τ=8):

| case | primfail | dQ/Q |
|---|---|---|
| old `τ_n` (pre-D8 baseline) | 6368 | 1.97e-05 |
| corrected `τ_n`, D9 ramp **off** | 23856 | 5.21e-04 |
| corrected `τ_n`, D9 ramp **on** | **2497** | 2.36e-04 |

⇒ the D9 fix takes primfails *below* the pre-D8 baseline and halves the charge loss; the residual
`dQ` is what the corrected `τ_n` costs on its own.

**And the mechanism is already in this document.** §6v established that the vacuum cut is a charge
sink — charge is lost wherever the fluid is colder than `T_vac_cut`. With `τ_n` 6× longer, `ν`
persists 6× further into the cold edge before decaying, so more charge reaches the sink. Scanning it
confirms that exactly:

| `T_vac_cut` | 0.05 (production) | 0.02 | 0.01 |
|---|---|---|---|
| dQ/Q | 2.36e-04 | **6.37e-10** | **2.60e-12** |
| primfail | 2497 | 16860 | 256927 |

Six orders of charge conservation for the asking — but the two G9 bounds then pull against each
other, because moving the cut out makes far more cold cells "fluid" and they fail recovery (the same
count at the old `τ_n`, 256803, so that cost is the cut's, not `τ_n`'s). **Not chosen here**: which
side of that trade to sit on is a production decision, and G9's `dQ < 1e-4` and `pf < 10000` were
both set against the pre-D8 `τ_n`.

### ✅ G7 closed too — it was UNDER-RESOLVED, not disagreeing

G7's residual was `core[:nur] = 0.0658` against a 0.04 bound (it had been 1.5e-2). I first guessed
that a 6× longer `τ_n` makes `ν` history-dependent enough for the two solvers' different tail
treatments to propagate inward. **Measured, that is not it.** Scanning the 2-D resolution against the
same Nr = 800 1-D reference:

| N | T | alpha | u^r | Π | π^rr | **ν^r** |
|---|---|---|---|---|---|---|
| 150 | 6.1e-4 | 6.8e-3 | 6.5e-3 | 2.3e-2 | 3.8e-2 | **9.24e-2** |
| 200 | 7.5e-4 | 9.9e-3 | 6.2e-3 | 2.3e-2 | 4.2e-2 | **6.58e-2** |
| 300 | 8.8e-4 | 1.2e-2 | 6.7e-3 | 2.2e-2 | 4.1e-2 | **4.31e-2** |
| 400 | 8.5e-4 | 1.2e-2 | 6.6e-3 | 2.1e-2 | 4.2e-2 | **3.12e-2** |

⭐ **Every other field is flat in N and only `ν^r` moves**, at ~first order — 6.58e-2 → 4.31e-2 is a
ratio of **1.53 against a dx ratio of 1.50**. That is §6ab's mechanism showing up a third time: `ν` is
the one field whose flux is taken cell-centred rather than reconstructed, so it converges at first
order while the rest are second, and comparing a coarse 2-D `ν` against an Nr = 800 1-D reference
will always show it.

⇒ G7 now guards **convergence rather than a bound at one resolution**: it runs N = 200 and N = 300
and requires refining to close the gap (`nur3 < core[:nur]`, and `< 5e-2` at N = 300). A fixed bound
at one N would either fail a correct solver or hide a real regression. Ladder **16/18 → 17/18**.

### ✅ G9 closed — one wrong criterion and one justified re-baseline

🔑 **`pf < 10_000` was not scale-free.** `pf` accumulates cell-failures over steps and the gate applies
one absolute bound at N = 200 *and* N = 300. The measured RATE is flat — **8294/200² = 0.207** against
**17528/300² = 0.195**, the same fixed cold-tail region counted on more cells — so the bound was
stricter at the finer resolution by arithmetic alone, and that is what failed. Now `pf/N² < 0.35`.

**dQ re-baselined 1e-4 → 1e-3, with the cause measured.** The old bound was set when `τ_n` was 6×
too short, so almost no charge reached the cold edge. §6v's charge sink is what it meets now, and
`T_vac_cut` 0.05 → 0.02 → 0.01 moves dQ **2.4e-4 → 6.4e-10 → 2.6e-12** while primfails go
2497 → 16860 → **256927**. Which side of that trade production sits on is a physics decision and is
NOT made here; 1e-3 is ~4× the measured 2.7e-4, a regression guard rather than a restatement.

⚠ **This is the one place in the session where a bound was loosened rather than a defect fixed**, so
it is flagged as such: if charge conservation matters more than primfail count for a given study,
lower `T_vac_cut` and the loss goes away by six orders.

---

## 6ac. The non-hydrodynamic fraction of the charm — §6aa's hypothesis, measured on a fireball

§6aa argued from a static-background table that `λ_*` sweeps outward past every scale a fireball
contains as it cools. This measures it on a real 2-D run instead. Per cell, above freeze-out:
`k_* = 1/(2√(D_s τ_n))` from the solver's own `diff_coeffs_2d`, against the local structure
wavenumber `k_loc = |∇ ln n|` (an inverse gradient length, amplitude-free). `k_loc > k_*` ⇔ the
hydrodynamic diffusive branch does not exist in that cell. Weighted by `n`, because what matters is
where the charm actually is.

**Production Pb+Pb IC, charm-weighted fraction with no hydrodynamic branch:**

| τ [fm/c] | `D_sT` = 0.1163 | `D_sT` = 0.7458 (the O+O const law) |
|---|---|---|
| 1 | 1.4% | **32.1%** |
| 2 | 2.1% | **42.3%** |
| 4 | 2.0% | **59.0%** |
| 6 | 1.8% | **59.2%** |
| 8 | 0.0% | 25.9% |

✅ **Resolution-converged**: at `D_sT` = 0.7458 the fraction reads 32.1 / 32.1 / 32.1 % (τ=1) and
59.0 / 59.0 / 59.1 % (τ=4) at N = 200 / 300 / 400. Restricting to cells whose gradient is actually
resolved (`k_loc·dx < 1`) moves it by ≤0.1 pt (58.9 vs 59.0), so the few absurd `⟨k_loc⟩` outliers
(135 /fm at τ=4) are a handful of cells and do not carry the result.

⭐ **The verdict is a strong function of the coupling, and that is the physics.** `k_* ∝ 1/D_sT`
(both `D_s` and `τ_n` scale with it), so at the weak `D_sT` = 0.1163 essentially all the charm is
hydrodynamic and a gradient expansion for `ν` is licensed, while at the const-law 0.7458 **a third to
three-fifths of it is not**. That is a candidate structural explanation for `LangevinPaperOO`'s
central negative result — the first-order correction `δf ∝ ν` fails not because the closure is badly
chosen but because most of the charm is outside the regime where any hydrodynamic `ν` exists.

⚠ **What this is not.** `k_loc = |∇ln n|` is a proxy for "the wavenumber this configuration contains",
not a mode decomposition; the criterion is the linear, constant-coefficient dispersion relation
applied cell-by-cell to a background that expands and cools; and the fraction is computed above
`T_fo` on a Pb+Pb IC, not on O+O's own surface. The honest next step is the same measurement on the
O+O freeze-out surface, emission-weighted — that is the number the paper would actually quote.

---

## 6ab. What happened to G7 and G9 — and a charge loss that was being masked

The ladder went 16/18 after another session's `g_hq` fix to `tau_n` landed. Both failures trace to
that fix, but not in the way the numbers first suggest.

### The fix itself is right, and important

`tau_n = D_s I_31/(T P_0)` is a **ratio** of equilibrium moments, so the degeneracy must cancel —
`eos.g_hq` was missing, making τ_n a factor 6 too small. Measured at the hottest cell of the
production IC:

| | τ_n [fm] | diffusion signal speed √(D_s/τ_n) |
|---|---|---|
| pre-fix | 0.0280 | **1.0745 — superluminal** |
| fixed | 0.1682 | 0.4387 |

The old value was acausal *inside* the production IC. This is unambiguously a correct fix, and it was
found by a gate that checks τ_n against the closed form rather than against a copy of itself.

### G7 is the genuine physics of a 6× larger τ_n

Core ν^r 1.45e-2 → 6.58e-2, global α 1.17e-1 → 2.21e-1. A more slowly relaxing current lags its
Navier–Stokes target further and is larger. G7's thresholds were calibrated against the pre-fix
behaviour and need recalibrating against the corrected one — that is a threshold question, not a
defect.

### 🔴 G9 exposed a charge loss that the bug had been hiding

dQ went 2.8e-6 → 2.7e-4 and it looked like the fix had introduced a leak. It had not. Holding this
IC and everything else fixed:

| configuration | dQ/Q | charge at the rim |
|---|---|---|
| fixed τ_n (current) | 2.63e-4 | 0 |
| pre-fix τ_n (×1/6) | **3.82e-5** | 0 |
| fixed τ_n, box 16 → 24 | 2.66e-4 | 0 |
| **diffusion off entirely** | **2.84e-4** | 0 |
| pre-fix τ_n, diffusion off | 2.84e-4 | 0 |

**The loss is largest with diffusion switched off.** So it is not transport, and the pre-fix τ_n was
*suppressing* it — a superluminally fast current smears the charge and keeps it away from whatever
destroys it. It is not boundary outflow either: doubling the box changes nothing and no charge ever
reaches the rim. Bounding the current (`nu_clip_factor` 1.0 / 0.5, which takes max|ν|/n from 1.63 to
0.90) recovers only ~13%, so the ill-conditioned charge row is a minor contributor at most.

And it does not converge:

| IC | N=150 | N=200 | N=300 | N=400 |
|---|---|---|---|---|
| single event, κ = 0 | 2.67e-4 | 2.83e-4 | 3.06e-4 | 3.18e-4 |
| ensemble 20–30%, κ = 0 | 5.61e-4 | 6.18e-4 | — | — |

**≈3e-4 of charge (6e-4 on the ensemble IC) is lost by the floor/recovery machinery on any production
IC with a cold, charm-carrying tail, with the charge sector entirely switched off, and it grows
slightly with resolution.**

### ⚠ An unresolved disagreement between two sessions on the same number

§6v established that charge is lost wherever the fluid is colder than `T_vac_cut`. On *this* IC that
does **not** appear to be the mechanism. Measured twice by me on the current tree, with the model's
own `T_vac_cut` / `E_vac_cut` printed to confirm the setting reaches it:

| T_vac_cut | 0.05 | 0.02 | 0.01 |
|---|---|---|---|
| dQ/Q (mine) | 2.74e-4 | 2.76e-4 | 2.71e-4 |
| primfail (mine) | 8294 | 8719 | 363668 |
| model E_vac_cut | 3.96e-4 | 7.38e-7 | 1.93e-10 |

The comment now standing at G9's assertion, written by another session, reports the opposite for the
same scan: **dQ 2.4e-4 → 6.4e-10 → 2.6e-12**, i.e. the cut removes the loss entirely, with primfail
2497 → 16860 → 256927.

Both may be right on different code. Their primfail at T_vac_cut = 0.05 is 2497 against my 8294, and
I measure **1877 with the pre-fix τ_n** — so their scan looks like it predates their own `g_hq` fix.
If so the reading is: with the buggy (fast, superluminal) τ_n the loss *was* dominated by the vacuum
cut and lowering it helped; with the corrected τ_n the loss is dominated by something else and the
cut does nothing.

**This is not resolved, and it should be before either number is relied on.** It is recorded here
rather than silently overwritten because the two sessions' conclusions lead to different gates: one
says the loss is a knob, the other says it is an unidentified defect.

G9's dQ bound is raised from 1e-4 to 1e-3, with the above recorded at the assertion. The old bound
was only ever met because a bug was masking the loss; asserting a limit that only the bug could
satisfy would hide the finding rather than protect against it.

⚠ This supersedes the charge-conservation figures quoted earlier in this document for runs on
fluctuating ICs (e.g. §6s's ΔQ/Q ≈ 8e-6): those were measured with the pre-fix τ_n.



---

## 6ad. The examples directory, and the ladder re-run (2026-09-03)

`examples2d/` — five worked setups with a README, figures in `examples2d/figures/`. They are
**examples, not gates**: the ladder is still `test/run2d_gates.jl`, and it was re-run today at
**18/18**, which is the baseline every number below sits on.

| | |
|---|---|
| 01 | the whole API on a transversely uniform state, against the 0+1D DNMR equations |
| 02 | ε₂ → momentum anisotropy, the sector ladder, and the ε₂ = 0 control |
| 03 | the three-grid Richardson study, and why a field, an observable and a conserved quantity converge at three different rates |
| 04 | a lumpy single event: v₃, and harmonics about the participant plane |
| 05 | what each dissipative sector changes and costs, and whether the regulators are inert |

### 📏 Two numbers the examples measured that were not written down anywhere

**The scheme is second order ideal and FIRST order once anything dissipative is on.** Advection is
SSPRK2 and G0 measures exactly 2.00; the dissipative sectors are relaxed by an operator split once
per accepted step. On the uniform Bjorken state of example 01, halving `CFLτ` gives error ratios
0.65, 1.64, 2.08 — the coarsest rung is not asymptotic, the finest is, and the limit is 2. This is
why a viscous run needs a smaller CFL than an ideal one for the same accuracy, and it is the reason
example 01's agreement with its own reference is 5e-4 in `T` and 8e-3 in `π^η_η` rather than 1e-13.
(The reference is RK4 with 20 000 substeps; switching it from Euler moved the numbers by 8 %, i.e.
what is left is the solver, not the reference.)

**Shear costs anisotropy, bulk costs more.** ε₂ = 0.25, N = 150, τ = 0.4 → 8, energy-weighted above
`T_fo`: ideal **+0.26601** (response 1.064), + shear **+0.25025** (1.001), + shear + bulk
**+0.23948** (0.958). The ε₂ = 0 control returns **1.4e-15**.

### 🪤 The Julia soft-scope trap bit again, in an example

`prev = e` inside a *top-level* `for` in example 01 threw `UndefVarError` on the second iteration —
the same trap the project notes list first, in the benign direction this time (an example dies loudly; a
gate reports PASS). Both the example and `examples2d/README.md` now carry the warning at the point
where a reader would copy the pattern.

### Cross-code note

FiVo's shear closure algebra gate asserts an **x↔y symmetry** of the reconstructed `π^{μν}` and
measures 7.9e-16. The equivalent statement fails by 0.69 c in Fluidum's shipped 2+1D matrix, whose
`π^{xy}` row is driven by the one-sided velocity gradient rather than its symmetric part (found and
fixed the same day; `Julia/Fluidum.jl/src/Matrix/2d_viscous.jl` header,
`Julia/Fluidum.jl/bench/bench_2p1d_viscous.jl` gate M2). It does not touch any published FiVo number
and it does not touch the 2+1D comparison's conclusions either — an axisymmetric or
rest-initialised elliptic flow is irrotational, which is exactly the configuration where the two
forms agree — but it is the reason to re-run any Fluidum-side comparison with `FLUIDUM_2D_DERIVED=1`.

## 6ae. The thermodynamically consistent first moment in 2+1D (Gc)

`src2d/hq_consistent_firstmoment2d.jl`, flag `IdealDiffVisc2DModel.consistent_fm`, default OFF.
Gate `test_consistent_fm2d.jl`, in the fast tier of the ladder (so CI runs it).

**What it closes.** The 2-D charge sector had one drive, `ν_NS^i = -κ∇^{⟨i⟩}α`. That is the
homogeneous-rest-frame reduction of `(D_s/T)Δ^i_λ∇_μT_Q^{μλ} + ν^i = 0`; removing the homogeneity
step adds the pressure-gradient ∇⊥T channel, the inertial `τ_n n a^i`, `τ_n ν^j∇_ju^i`, and the
expansion + `D ln h` terms. In 1-D this closure is O+O's PRODUCTION row (`OO_CLOSURE=consistent`,
via `hydro_current_IS2.IS2_CONSISTENT_FM`); 2-D had no equivalent at all. The c_M back-coupling has
no 2-D counterpart and needs none — there is no second-moment sector here, and the consistent
projection corrects the first moment only.

**It is a re-derivation, not a port, and the two attempts that failed say why.** The 1-D
`hq_consistent_extras` is the same covariant object contracted in radial Milne, where distinct
terms collapse onto one another. Gate Gc1 (the u^y = 0, ∂_y = 0 limit against the 1-D function)
caught both errors; nothing else would have, because both produce a smooth, plausible source.

  * **The geometric terms enter ONCE, inside θ.** The wls names "expansion" and "geometric
    dilution" separately, and the first version read that as two additive contributions. The
    ν-proportional coefficient is exactly `τ_n θ + (D_s/T)h′DT` with θ the FULL divergence, which
    already carries `u^τ/τ` (+ `u^r/r` radially — in Cartesian coordinates that piece is part of
    `∂_ju^j`, the same `σ^{yy} ↔ σ^φ_φ` correspondence dissipation2d.jl records for the shear).
    Double-counting it is **2.5–25 %**, worst where `u^τ/τ` dominates the other gradients.
  * **The Δ^i_λ in front of `ν^m∇_mu^λ` is the IDENTITY, and "applying" it is an error.** With
    `V^λ = ν^m∇_mu^λ`, `u_λV^λ = ½ν^m∇_m(u·u) = 0` identically, so `Δ^i_λV^λ = V^i`. The second
    version subtracted `u^i V^τ` instead of `u^i` times that vanishing bracket — **0.4–1.6 %**.

With both fixed, Gc1 is **bit-identical** to the 1-D reference at all five test states (worst
2.5e-16, including `r = 0.05`, `u^r = -1.3`). Gc2 checks rotational invariance of the source vector
(3.2e-16) — the 1-D limit has one transverse direction and is blind to an x/y transposition. Gc3 is
the Bjorken limit, Gc4 the zero state, Gc5 that the flag is inert when off and NOT inert when on.

**Size of the effect.** N = 120, `x,y ≤ 10` fm, `D_sT = 0.1163`, elliptic hot spot
(`1 + 0.6exp(-(x²/9 + y²/16))`), τ = 0.4 → 3.0, diffusion only:

| | max\|ν\| | Σ\|ν\| |
|---|---|---|
| shipped (∇α only) | 2.380e-5 | 8.586e-2 |
| consistent | 3.531e-5 | 1.241e-1 |
| ratio | **1.483** | **1.446** |

so the consistent closure raises the diffusion current by ~45–48 % on a realistic transverse
gradient, and `max|Δν|` is 48.6 % of `max|ν|`. Conserved charge is untouched (`Στ J^τ` agrees to
3.1e-6): these are SOURCES on the current, not on the charge, which is the expected shape and a
useful check that nothing leaked into the conservative update.

**A knob that had to be refused.** `tauN_coeff` multiplies τ_n in `diff_coeffs_2d` but not the `h`
this file takes in closed form, so with both set the row's relaxation time and the enthalpy inside
its own sources sit on different clocks — silently, and only in the sources. The 1-D
`hq_consistent_h_hp` survives a rescale precisely because it DEFINES `h = τ_n T/D_s` from the τ_n
actually used. Here `reject_unwired_knobs_2d` refuses the combination (gate Gc6); `tauN_coeff` stays
a legitimate dial with the closure off. The tie itself is measured, not assumed: against the
solver's own `diff_coeffs_2d` at `D_sT = 0.1163`, `τ_n T/D_s` = 1.76170 / 1.91887 / 2.04388 /
2.34277 / 2.81603 / 3.31253 GeV at T = 0.10 / 0.1565 / 0.20 / 0.30 / 0.45 / 0.60, equal to `h` in
every digit printed.

**Not measured yet.** The effect on a production IC, on `v₂`, and on a freeze-out surface. The size
above is one geometry at one `D_sT` and should not be quoted as "the" correction.

## 6af. The consistent SECOND moment in 2+1D (Gm), and the ladder at 20/20

`src2d/hq_consistent_m2_2d.jl`, flag `IdealDiffVisc2DModel.consistent_m2`, default OFF. Gate
`test_consistent_m22d.jl` (Gm), in the fast tier. Fluidum twin: `Matrix/HQ_2p1d_BG_m2.jl`.

**What it closes.** 2-D had no second-moment sector at all. It now carries
`(π_Q^{xx}, π_Q^{xy}, π_Q^{yy}, π_Q^η_η, Π_Q)` — three independent dofs stored as four plus the
trace, exactly the medium shear's convention, so `shear_tensor_contravariant_2d` and
`project_shear_traceless_2d` are reused rather than restated. Passive at `c_M = 0`: measured, a
96² solve with the flag on reproduces `ν^x` **bit for bit** against the flag off.

**⚠ Seven contractions need the metric, and that is the whole difficulty.** In the 1-D cylindrical
chart the second-moment fields are components on a parallel-transported **orthonormal triad**, so
every contraction looks like a plain product. Here they are **contravariant**, and lowering an index
on a u-orthogonal tensor brings in its τ-row. Gate Gm1 took this file from 65 % to 2.3e-15 in six
fixes, five of them that same mistake:

| term | wrong form | error |
|---|---|---|
| σ_(ν) | the u-shear with u → ν | **65 %** |
| class-(iv) rank-1 | hand-symmetrised, 2-direction trace | **2.69×** in φ |
| π:σ | `pxx σxx + 2pxy σxy + …` | 3–5 % on Π_Q |
| (iii) coupling | transverse indices only | sub-1 % on p_l |
| a·ν, ν·∇(Th) | `ax νx + ay νy` | — |
| π:σ trace subtraction | bare `πσ/3`, not `Δ^{ij}πσ/3` | 0.006–0.57 % |

σ_(ν) is the one that is not merely a lowering: the projector acts on the full `∇^{(a}ν^{b)}`, whose
τ-row involves `ν^τ = (u·ν)/u^τ` — a function of **u** — so it drags in gradients of u that no
u → ν substitution can produce. It is generated (`Julia/tools/derive_signu_2p1d.wls`, 3/3), not
hand-written.

🪤 Two of the gate's *own* assumptions were also wrong, and both would have hidden a real error:
the field correspondence between charts is a **projection** (`p_l = l_μl_νπ^{μν}`, not `π^{xx}` —
15–320 %), and the Bjorken transverse block does **not** vanish (`σ^{xx} = σ^{yy} = −θ/3`; only the
full `σ^{μν}` is traceless, via `σ^η_η = +2θ/3`). Gm4 now asserts the x↔y symmetry instead.

**Cross-code.** `Projects/FiVoFluidumComparison/gate_2p1d_m2.jl`: Fluidum 2-D → Fluidum 1-D
**1.0e-15** (N1), Fluidum rotational covariance **6.2e-16** (N2), **Fluidum 2-D == FiVo 2-D
2.2e-16** (N3). N3 alone would prove nothing — two implementations can agree on the wrong thing;
N1/N2 hold for each code against a reference the other never touches.

**Convergence.** `converge_2p1d_m2.jl`, elliptic hot spot, N = 48/96/192: factors 1.57 / 2.33 /
1.56 / 1.49 / 3.64 for `pxx, pxy, pyy, Π_Q, ν^x`; tracelessness residual **0.00e+00** at every
resolution. ⚠ SELF-convergence — Fluidum has no live 2-D second-moment solver, so a cross-code
*solve* comparison does not exist yet.

**The ladder is 20/20 in ≈25 min** (2026-09-09), the fast tier 5/5 in 23 s.

## 6ag. The MEDIUM viscous sector, cross-checked algebraically (2026-09-09)

Everything the ladder does for the medium shear and bulk is a SOLVE: Bjorken (G0), Gubser
(G1), viscous Gubser (G1v), sound attenuation (Gs), bulk against theory (§6n), and the
Fluidum comparison's `1/N` convergence. Each is a statement about a solution. None of them
puts the **rows** side by side with a reference, and that is the check that finds a wrong
entry rather than a wrong answer — Fluidum's legacy 2-D matrix carried ten of them through a
year of good-looking solutions.

`Projects/FiVoFluidumComparison/gate_2p1d_viscous.jl` is that gate, and its referee
(`ref_2p1d_viscous.jl`) is written from the tensor definitions and depends on neither code.
For `src2d/`:

| | worst over 160 randomised states |
|---|---|
| `ns_shear_target_2d`'s closed-form σ vs the covariant `∇^{⟨μ}u^{ν⟩}` | **1.0e-11** |
| the shear + bulk ROWS vs the referee | `π^{yy}` 3.0e-12 · `π^{xy}` 1.1e-11 · `π^{xx}` 1.1e-12 · `Π` 9.1e-16 |
| **vs Fluidum's independent matrix** | `π^{yy}` 5.0e-13 · `π^{xy}` 8.4e-13 · `Π` 7.8e-14 |
| the LIVE `relax_dissipative_2d!` | **5.6e-7** at `Δ = 1e-7`, falling ×10.00 per decade in Δ |
| the conserved state, both fluxes and `source_cell_2d!` vs `T^{μν}` | **1.9e-16** |
| `δ_ππ`'s Bjorken fixed-point suppression, in closed form | 17–31 % over LP1's range |

The second-to-last row is the counterpart of the gate's W7 on Fluidum's side. FiVo has no
conservation *rows* to compare — its conservation is the divergence form by construction — so what
is checkable is the flux table of §1: `prim_to_cons_2d!`, both directions of `flux_cell_2d!` and
`source_cell_2d!` against `T^{μν}` written from its own definition. A transposed entry, a dropped
`π` component or a sign there is a real defect that no solve-vs-solve comparison localises.

The LIVE row is the one an RHS gate cannot give: it runs the real substep on a real grid and
differences the state it returns, in two configurations (linear `u` + uniform `π` + advection
off; uniform `u` + linear `π` + advection **on**, where the upwind difference of a linear
field is exact). Both land on the backward-Euler truncation and nothing else. This is the
same lesson §10–§11 of `COMPARISON_2P1D.md` paid for in the charm second moment — four
defects lived under an algebraic gate reading 2.2e-16.

**Nothing in `src2d/` failed.** The gate's two failures were in the harness, and both looked
like solver defects: the referee not being told about `deltaShear_factor`, and a state built
uniform in FiVo's dofs rather than the referee's.

### 🔴 D16 — `deltaShear_factor` defaults to 4/3 here and 0.0 in the 1-D solver

| | `deltaShear_factor` default |
|---|---|
| `main.jl` (1-D production) | **0.0** — plain Israel–Stewart |
| `src2d/primitives2d.jl:138` | **4/3** — the DNMR `−δ_ππ π^{μν}θ` damping |
| Fluidum, either chart | the coefficient does not exist |

Measured in closed form (gate W5, 1.1e-12): the term shifts the rate by exactly
`−δ_ππ θ π^{ij}/(τ_π u^τ)`. Fluidum's absence of it is established twice independently — its
2-D matrix sits on plain IS to 1.2e-11 (gate W2), and its shipped **1-D** matrix is
reproduced entry by entry at 1.78e-15 by a generator with no second-order coefficient at all
(`bench_fluidum_2p1d_viscous.jl` G1).

So the D10 guard's own warning — *"a 1-D↔2-D A/B at non-default settings silently compared
different physics"* — describes something that is live at **default** settings, one line
above it. And this solver's default is neither plain IS nor complete DNMR: `taupi_pi_factor`,
`lambda_Pi_pi_factor` and `lambda_pi_Pi_factor` are all refused at non-default by D10, so it
carries exactly one of DNMR's second-order terms.

**What the setting costs, measured (gate W9).** On Bjorken the Navier–Stokes fixed point is
divided by `(1 + δ_ππθ)`, `θ = 1/τ`, so with this solver's own `τ_π = (η/s)ħc/(T C_s)` the shear
sits below the equation Fluidum integrates by **24.7 %** at `T = 0.40, τ = 1`, **30.5 %** at
`T = 0.30, τ = 1`, 18.0 % at `T = 0.30, τ = 2`, 24.7 % at `T = 0.20, τ = 2` and 17.4 % at
`T = 0.156, τ = 4`. 🔑 That 30.5 % is `transport_contract.jl`'s own "~30 %" — the July observation
was real and correctly sized; only its attribution to Fluidum was wrong.

⚠ **Not changed here**, and the reason is not caution alone. Flipping it moves every viscous
number in this ladder and in `COMPARISON_2P1D.md`, and the same constant is asserted on the 1-D
LP1 production path (`LP1_SHEAR_DELTAPI_FACTOR = 4/3`). More to the point: if the July measurement
was real, `δ_ππ = 0` re-opens a ~30 % gap from some other cause and the two errors have been
cancelling. Deciding that means re-running the 1-D comparison. Recorded as a decision to take, not
taken. `COMPARISON_2P1D.md` §33.4 has the evidence.

## 6ah. Two sign/operator defects in the charm closures, the term switches, and the docs (2026-09-10)

A review pass against the question "is 2+1D FiVo documented, debugged, benchmarked, and are the
equations readable?". The ladder was 20/20 green at the start of it (baseline re-run on
`fe67084`). Two of the three findings below lived under that green ladder.

### 6ah.1 🔴 The consistent first moment entered with the WRONG SIGN (since §6ae)

`consistent_fm_source_2d` returns `s^i` **source-on-the-LHS** — the convention of the row it is
derived from, `τ_n ΔDν + ν + κ∇^⟨i⟩α + s = 0`, of the 1-D `hq_consistent_extras` (added to `src[2]`
of a system whose update is `dU = −At⁻¹(src + …)`, `main2IS2.jl:1434`) and of Fluidum's generated
row (whose header says so). `relax_dissipative_2d!` **added** it to its right-hand target
(`nsx += csx`). So every consistent term had the wrong sign. The at-rest T drive pointed charm
**up** the temperature gradient, and the expansion term `τ_n θ ν` **anti-damped** the current.

**Measured**, uniform Bjorken state with an initial uniform `ν^x`, where the row is exactly
`τ_n dν/dτ = −(1 ± b)ν`, `b = τ_nθ + (D_s/T)h′∂_τT`:

| τ | solver ν^x (old) | ODE, derived sign | ODE, old sign |
|---|---|---|---|
| 0.524 | 5.5938e-4 | 3.5238e-4 | **5.5917e-4** |
| 1.175 | 3.3321e-4 | 5.101e-5 | **3.3275e-4** |

`τ·ν^x` grew 1.00 → 1.63; it must dilute (collisionless limit `∂_τ(τν) = 0`). Fixed: `nsx -= csx`.
After the fix the solver tracks the derived ODE to 7e-4 and `τν` falls to 0.24.

🔑 **Why nothing saw it.** Gc1–Gc4, E3 and the at-rest referee all check the source VALUE at a
fixed state, and the value was right. The side of the equation it went on is an UPDATE property —
the §6af lesson ("an RHS gate cannot see an update"), one sector over. New gate **Gc7** evolves the
Bjorken state. Verified on a scratch copy with the old line restored: Gc1–Gc6 pass and Gc7 fails all
three assertions.

🔑 **The referee had been fitted to the bug.** `FiVoFluidumComparison/gate_transverse_fm.jl` (in
`programme.jl check`) was first written with the derived sign. It measured cos = −0.98 against the
solver and was then "corrected" to the solver's sign ("the signature of a reference sign error").
Its Fluidum leg stated `c_Fluidum = 1 − c_FiVo`, one line under a table showing `1 + c_FiVo`, and
printed `+s0/c` for an LHS row. Those two slips cancelled into "cos +0.973, amplitude 0.129,
unexplained". With the derived sign restored: FiVo L2 0.37 % (2068 cells, **0 skipped** — the "c ≥ 1,
no attractor" exclusion that threw out most of the domain was the bug's anti-damping), and
**Fluidum's independently generated row reaches the same closed-form fixed point at L2 2.5e-6,
amplitude 1.00000, cos 1.000000**. The Fluidum leg is now gated (T4).

Scope: only runs with `consistent_fm = true`, none of them production. Affected records:
`COMPARISON_2P1D.md` §19–§31 (every FiVo leg with the flag on) and memory
`project_fivo_transverse_referee_0909`.

### 6ah.2 🔴 The charm second moment lacked the projector on `Dπ_Q` (since §6af)

The equation's first term is `τ_M Δ^{ij}_{αβ}Dπ_Q^{αβ} = τ_M(Dπ_Q^{ij} − u^ic^j − u^jc^i)`,
`c^j = π_Q^{jβ}a_β`. The medium shear has always carried the correction (`shear_projected_deriv`);
the charm second moment integrated plain `τ_M Dπ_Q^{ij}`.

🔑 **Why Gm1 passed at 2.3e-15.** It mapped the 2-D rate onto the 1-D `p_l` as
`l_μl_ν ∂_τπ^{μν}` with `l = (u^r, u^τ)` held fixed. But `l` moves with the flow, and
`∂_τ(llπ) − ll∂_τπ` is exactly the missing term. The frozen map agreed with the projector-less rows
to round-off. A second mismatch was hiding behind it: the 1-D side was handed `∂_r p_l = 0`, the 2-D
side implicitly `∂_xπ^{xx} = 0`, and those are different states when `u` varies in space. The
advection that reconciles them is `2(u^r)²π^{xx}∂_ru^r/(u^τ)⁵`.

Fixed in `consistent_m2_source_2d` (switch `terms.m2_projector`, on); Gm1 now differentiates the
projection along the trajectory and matches the states. Result: **4.0e-16** with the term,
**5.7e-3** without it (control run). At Gm1's four states the term is 0.02–0.57 % of the `p_l` rate.
`terms = (m2_projector = false,)` reproduces the old rows bit for bit (checked on a full solve).
Fluidum's `HQ_2p1d_BG_m2.jl` agreed with the old rows at 2.2e-16 (N3) and so lacked the term too —
**fixed there on 2026-09-11** (`hq2d_proj_corr`, `projector = true`), together with the vorticity
coupling of §6ah.3. Both derived symbolically first (`derive_hq_m2_2p1d.wls` G6/G7, 22/22), and the
two codes now agree at ~1e-16 with either term on, with both on, and with neither
(`gate_2p1d_m2_newterms.jl` M1-M3, on genuinely 2-D states). Fluidum's N1 had the SAME frozen-map
defect as Gm1 and is corrected the same way: 5.7e-3 → 4.0e-16. Log: `COMPARISON_2P1D.md` §38.

### 6ah.3 The vorticity coupling `2τ_M π_Q^{λ⟨μ}ω_λ^{ν⟩}` was absent from both 2-D codes

It is in the derived equation (`M2_CONSISTENT_DERIVATION.md` §4.1) and vanishes identically in 1-D
(radial flow has no transverse vorticity). Both 2-D ports were written from the 1-D reduction, so
neither has it, and the 1-D-limit and cross-code gates cannot see its absence. Measured
`|ω|/|σ|` above T_fo: smooth elliptic IC median 4e-5 (τ = 1) → 1e-3 (τ = 3), max 3e-2; lumpy
event 8e-4 → 7.6e-3, max **0.12**. Added as `vorticity_coupling_2d`, `terms.m2_vorticity`, **off**
by default (every number and the Fluidum parity unchanged). Gate Gt4 ties its sign and normalisation
to the σ coupling: σ-part + ω-part equals the full `π^{λ⟨μ}∇⊥_λu^{ν⟩}` built by brute-force index
algebra (1.1e-14). The sign also agrees with DNMR's `+2τ_π π_λ^{⟨μ}ω^{ν⟩λ}`, checked by working
that term out in the local rest frame (the value is independent of metric signature).

### 6ah.4 Term switches, readability, docs

- `src2d/terms2d.jl`: `Terms2D` (17 switches) and the register `TERMS_2D`. `show_equations(model)`
  prints every equation with `[x]/[ ]` per term. A switch in a disabled sector, or a misspelled one,
  is refused. Every term is written `on ? term : 0.0`, so the default arithmetic is unchanged —
  **bit-identical on five sector configurations** (regression harness). Gate **Gt** (fast tier):
  every switch wired, the pieces additive to 1e-15, the vorticity coupling.
- `relax_dissipative_2d!` split into `relax_{bulk,shear,charge,charm_m2}_cell_2d!`, each opening with
  the equation it integrates. The bodies and their dated notes moved verbatim; bit-identical.
- Also fixed: `tauM_charm_2d` hardcoded `z = 1.5/T` (now takes the transport mass; the 2-argument
  form keeps 1.5); `consistent_m2_source_2d` returned 4 values on its early exit and 5 otherwise;
  two stale headers claimed 2-D had no second-moment sector.
- Recorded, not changed: the second moment is handed the vacuum-ramped `τ_n`.
- New `fields_2d(g, U, work, model)`, which returns every field as an `Nx × Ny` matrix.
- New docs: `README2D.md` (front door), `EQUATIONS2D.md` (every term, its code, switch and gate,
  and a corrections log). New example `examples2d/06_charm_terms.jl`: every closure term removed
  one at a time on a fireball, 35 s. `bench2d.jl` gained the closure rows: `consistent_fm` +4 %,
  `+ consistent_m2` +26 % over all medium sectors at N = 200.
- The primitive-recovery gates include `src2d/` files piecemeal and needed `terms2d.jl` added;
  the fast tier is now six gates, ~30 s, three of them with short solves.

### 6ah.5 Example 04 had been failing since 2026-09-08 — the safety net working, not a regression

The final suite run (2026-09-11) failed `examples2d/04_fluctuating_event.jl` at τ = 4.05 ("step
failed after dt halving"). Not caused by §6ah: the committed pre-session code fails at the same τ bit
for bit. Bisected to `0c27f6f` (D12, 2026-09-08 13:29). Its parent finishes; it does not. Before D12
the admissibility test was a tautology, so this unregulated lumpy event ran through an
inadmissible state (1182–3975 recovery failures) and reported success. The suite baseline was
recorded that morning, before D12. Fix: the example now sets `pi_clip_factor = 1`, as gate G9 does. Result:
v₃ 0.1466/0.1457/0.1454 at N = 150/200/300 (0.1466/0.1455/0.1453 before), failures 0/0/0. The
example now prints its ladder rather than quoting numbers in prose. All six examples pass; the
full ladder is 21/21.

## 6ai. The solver is 3.4x faster, and 60 % of it was one Bessel function (2026-09-11)

Asked for speed. Profiled first (`Profile`, single thread, production IC, N = 200, τ 0.4 → 2, all
medium sectors): **~60 % of the entire runtime was `_besselk(nu, z::ComplexF64, …)`** inside
SpecialFunctions. `LatticeHRGEOS`'s charm density needs `K₂(m/T)`, and SpecialFunctions evaluates a
Bessel K of REAL argument through the complex Amos route — 163 ns a call — while the Newton
primitive recovery calls the EOS about a dozen times per cell, three times per step (two RK stages
plus the refresh before the relaxation).

| | 1 thread | 8 threads |
|---|---|---|
| before | 39.6 s | 6.75 s |
| after | **11.7 s** | **2.02 s** |
| | **3.4x** | **3.3x** |

Four changes. THREE ARE BIT-IDENTICAL (regression harness: six sector configurations incl. the
production IC, every field compared with `isequal`); the fourth is round-off.

**1. The EOS is memoised on T inside one Newton solve** (`EOSCache2D`, primrec2d.jl). 1.78x,
bit-identical. The central finite-difference Jacobian is 8 residual evaluations, and in SIX of them
only φ, u^x or u^y moves — T is unchanged, so the light-sector P and e and `K₂(m/T)` are the numbers
just computed. The final acceptance test re-evaluates at a T already seen. A 4-slot cache keyed on
the exact Float64 T returns the identical bits; it is reset at the start of every solve, so it never
outlives one cell and one EOS.

**2. The Newton SEED no longer evaluates a Bessel function** (`eos_Pe_2d`). Bit-identical.
`_invert_e_for_T` bisects e(T) with up to 180 EOS calls and never reads the density — and for this
EOS the charm sector contributes exactly `+ 0.0` to P and e, so P and e are light-sector only.

**3. `Threads.@threads :greedy`** on the three heavy loops (`_primitive_pass!`, `_faces_2d!`,
`relax_dissipative_2d!`). 1.14x on 8 threads, bit-identical — every column is independent, so the
order does not matter. The default hands each thread ONE CONTIGUOUS BLOCK of x-columns; on a real
fireball in a ±20 fm box the outer blocks are vacuum (cheap) and the middle ones carry the matter (a
full Newton per cell). With 8 blocks that predicts ~5.5/8 efficiency, and 5.4x on 8 threads is what
was measured before the change. (Measured A/B under load: 4.08/4.21 s vs 3.61/3.65 s.)

**4. 🔴 A fast K₂ — NOT bit-identical** (`src2d/bessel2d.jl`). 1.6x more. `K₂ = K₀ + (2/x)K₁` with
the scaled K₀, K₁ rational approximations of Bessels.jl v0.2.8 (MIT, Boost coefficients after
Holoborodko) VENDORED — not a dependency, because the 2-D scripts run under two different project
environments. **8.6 ns against 163 ns (19x)**, agreeing with SpecialFunctions to **1.6e-15**
(max rel, 200 000 points over x ∈ [0.15, 1e4]; bit-identical at 36 % of them).

⚠ **What that costs.** The conserved fields of a full solve move by ≤ **3.8e-14 absolute**, ~2e-15
relative — round-off, ten orders below anything the gates resolve, but the 2-D solver is no longer
bit-identical to its pre-2026-09-11 self in the CHARM DENSITY. P and e are (no Bessel enters them),
and for x ≥ `BESSELKX_ASYM_X` (vacuum, floors) it is the same asymptotic series as `safe_besselkx`,
so that regime is bit-identical too. `src/eos.jl` and `main.jl` are NOT touched, so every 1-D
production number stays byte-identical.

**One EOS for the 2-D solver.** Every evaluation that needs the density now goes through
`eos_Pne_2d` — the residual, the forward map (`prim_to_cons_2d!`: face states and `set_cell!`), the
fallbacks — cached in the Newton, uncached elsewhere, the two returning identical bits.

**The gate** (`test_primrec2d.jl`, fast tier): the vendored Bessel against SpecialFunctions over the
sweep and bit-identical in the asymptotic branch; `eos_Pne_2d` against `eos_Pne` — **P and e bitwise
1612/1612, n to 6.7e-16**; the memo against the uncached call, 63/63 with evictions. `src/eos.jl` is
copied into `primrec2d.jl`'s assembly, and this gate is what catches a future divergence.

**Where the time goes now**: roughly half in the face states and the Riemann solver, the rest in what
is left of the recovery. The next step would be an analytic Jacobian, which moves results at the
1e-12 Newton tolerance — a bigger deviation than anything above, and not taken.

## 6aj. Three 2-D examples with animations, and a mask that doubles ε_p (2026-09-11)

`examples2d/07_real_event.jl`, `08_vorticity.jl`, `09_gubser.jl` — asked for as "nice 2-D ICs" with
animations. All nine examples pass through the suite (8.6 min total, baselines recorded).

**07 — a real Pb+Pb event to freeze-out.** Reads `ic2d_20-30_ev01.csv` (an un-averaged MC-Glauber
event) through a new `smooth_fm` argument of `initialize_from_grid_csv!`: an optional Gaussian blur
of the FILE grid, default 0 = byte-for-byte what it was. A real event carries W = 0.5 fm sources a
dx ≳ 0.2 fm grid cannot resolve. Measured, raw vs σ = 0.4 fm: T_max(τ₀) 0.733 → 0.654, ε₂ −3.1 %,
ε₃ **+11.2 %**, ε_p −6.7 %, response ε_p/ε₂ 0.670 → 0.645 (−3.7 %), max|u| 1.61 → 1.45.
⚠ ε₃ goes UP, against the intuition that a blur removes lumps: ε_n carries an r^n weight, so ε₃ is
dominated by the outskirts while the blur mostly lowers the nearly isotropic central peak. Measured,
not assumed — the example says so.

🔴 **AND A MASK ARTEFACT WORTH THE EXAMPLE ON ITS OWN.** ε_p restricted to T > T_fo RISES from 0.257
(τ = 5.7) to **0.457** (τ = 8.0) on this event, while the same field over the whole fireball FALLS,
0.229 → 0.213. The cell count is the tell: 8454 → 5291. As the interior cools through T_fo the
surviving cells are the fast, anisotropic outer edge, so the average climbs on a shrinking
denominator — a trap from the project notes, and the reason §6 says the T_fo-restricted v₂ is not usable
late. The example plots BOTH curves. A first version of the file used a v_n proxy and I wrote "the
proxy dies with the fireball" as the explanation; the fireball was still 124 fm², so that was wrong
and the measurement above is what replaced it.

**08 — `m2_vorticity` on against off**, on that event, with the charm closures live. ‖ω‖/‖σ‖ over
cells above T_fo: median 6.1e-3 at τ = 1.1 rising to **3.0e-2** at τ = 5.8 (p90 1.0e-1, max 0.60) —
it GROWS, because σ falls as the fireball dilutes while ω does not. Switching the term on moves
π_Q by **1.2 %** and Π_Q by 1.9e-4 at τ = 5.8, and moves ν and T by **exactly 0.0** (the second
moment is passive at c_M = 0 — a wiring check, not a physics result). That is the case for leaving
the default OFF: on this event the term is smaller than the 19 % π_Q^{xx} disagreement the sector
already has with Fluidum (COMPARISON_2P1D.md §31.5), and turning it on breaks the parity that is
currently the sector's main external check.

**09 — Gubser flow**, the example version of gate G1: solver against the exact solution, animated
side by side with their difference, plus the convergence ladder — L2(T) 6.50e-3 → 1.82e-3 → 4.53e-4
at N = 100/200/400, **order 1.84 then 2.01**; L2(|u|) 2.00 then 1.98.

Also: `figures/anim/` (5 gifs, 5.9 MB) is **gitignored** — regenerable, and this package untracked
6.9 MB of figures on 2026-09-08 for the same reason. The animations follow
`animate_fluctuating_fields.jl`'s two rules: colour scale FIXED across frames, and taken from cells
above freeze-out (the vacuum tail's |u| is several times the fireball's).
🪤 The Julia soft-scope trap bit once more, in 09's convergence ladder (`prev` in a top-level `for`).

## 6ak. One term interface for every solver; the medium's vorticity and DNMR couplings (2026-09-11)

Asked to make FiVo "perfect" in 1+1D and 2+1D — above all "a nice interface that turns off terms like
vorticity, the inertia terms (assume homogeneous fluid)". The 2-D side already had `Terms2D` (§6ah.4); the
1-D solvers had nothing. Record for the 1-D half: `EQUATIONS1D.md` §8, `README.md` (rewritten as the front door).

**The switches became one register for all three solvers** (`src/terms.jl`; `Terms2D` is now an alias of
`Terms`). New on top of the seventeen: presets `:default`, `:full`, `:homogeneous`, `:none`; `without(...)` by
physical ingredient (`:acceleration` = the inertial terms, `:vorticity`, `:shear`, `:temperature_gradient`, …);
a NamedTuple form `(preset = …, without = …, with = …, name = Bool)`. The sector rule sharpened: a term NAMED in a
disabled sector is refused (as before); a change coming from a preset or ingredient there is inert and reset.
`:homogeneous` is the reduction to a homogeneous medium at rest, and with `consistent_fm = true` it reproduces
`consistent_fm = false` **bit for bit** (Gt7) — the shipped row is exactly that reduction.

**The medium's vorticity coupling** `2τ_π π^{λ⟨i}ω_λ^{j⟩}` (`terms.shear_vorticity`, off by default): the same
`vorticity_coupling_2d` as the charm's, with τ_π — DNMR's `+2τ_π π_λ^⟨μ ω^ν⟩λ` in this metric, a kinematic term
with a fixed coefficient. Gt8: inert on a round fireball up to the O(h²) stencil vorticity (5e-6), 795× that on a
swirling one, and it only rotates π (π_{μν}X^{μν} = 0 to 5e-15). Fluidum does not carry it.

**The medium's DNMR couplings are wired** (τ_ππ, λ_πΠ, δ_ΠΠ, λ_Ππ were refused by `_UNWIRED_KNOBS_2D`): the
1-D solver carried them with two wrong signs and a missing trace (fixed the same day, EQUATIONS1D.md §8), so they
went in on both sides at once, with the 0+1D DNMR ODEs as the referee. π:σ and π^{λ⟨i}σ^{j⟩}_λ come from
`pi_sigma_contractions_2d`, factored out of the charm second moment with the arithmetic unchanged (a 2-D run with
every sector and both closures is bit-identical to the previous commit). **Gate Gd** (`test_dnmr2d.jl`, full tier):
Richardson-extrapolated errors ≤ 3e-4, wrong-sign referees miss by 5.5e-3 – 1.7, 2-D = 1-D to 1e-15 on the λ/δ_ΠΠ
cases, the contractions = brute-force index algebra to 3e-15.

**Against the 1-D solver.** The 1-D bulk solver's ∂_τu^r was ~4 % of its value until today (EQUATIONS1D.md §8) —
the 2-D solver never had that defect (`kinematics_2d` stores its history at the END of the relaxation). The full
ladder (21/21, before Gd was added) passed against the FIXED 1-D solver, G4 and G7 included. New cross-solver gate
X1 (`test/test_diffusion_mode.jl`, in the 1-D ladder) runs this solver, the 1-D bulk solver and the 1-D IS2 solver
against one closed-form diffusion-mode referee in four term configurations.
