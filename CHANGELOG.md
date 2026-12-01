# Changelog

Entries marked *(changes outputs)* change the numbers of a run.

## Unreleased

### Faster
- The charm solver `main2IS2.jl` is about ten times faster on one thread and uses several threads. Its results are the same to
  the last bit. Every face system is built once, the medium is tabulated per time level, the 2×2 block is eliminated directly
  and nothing is allocated per cell.
- The 1+1D bulk solver is about twice as fast. The Newton recovery no longer recomputes the Bessel function at a temperature it
  has already seen. Bit-identical.
- The 2+1D charm second moment evaluates its coefficients once per cell. Bit-identical.

### Fixed
- *(changes outputs)* `main2M2.jl`: the drag was too strong by 2π, and `nur` was the rest-frame current. It is now ν^r, as in the
  other solvers.
- *(changes outputs)* `main2M2.jl`: the inversion no longer starts from the multipliers of a cold or empty cell. All moments underflow
  there, and the division by zero spread a NaN over the grid.
- *(changes outputs)* `main2.jl` with `couple_alpha = true`: growing modes on fine grids. ν^r at a face is centred, the step knows the
  speed of the (α, ν^r) wave, and the snapshots contain the evolved α.
- `main2M2.jl` gave different results in every multithreaded run, and `Work1D.ok`, `Work1D.bad` and `Work2D.ok` could lose an
  entry. They were bit vectors written by several threads.
- `main2IS2.jl`: τ_n at m/T > 50, a step limit from τ_n, backgrounds that store v, and warnings where a background overrides
  `DsT` or ends before the run.
- `run_sim_2d!`: the ∂_τ history survives runs that are split into single steps, `on_dump` is not called twice at the end, ideal runs
  return the primitives of the last state, and `ok` is false when `max_steps` ends the run.
- `set_cell!` clears the cell first. Settings that would do nothing (`consistent_fm` without `enable_diff`, an unknown
  `charge_mode` or `shear_constraint`) are refused.
- 1+1D: Π with `relax_advect_Pi = false`, the charge-free `LatticeHRGEOS`, Bessel functions at vacuum temperatures, and snapshots of
  cells whose cold recovery fails.
- `run_sim_ideal_diff_visc` no longer writes spline files outside its output folder by default (`postprocess = false`). The command
  line still does.
- The 1+1D warning about a ringing ∂_τ u^r looks at the cells above 0.15 GeV. Before, it was given in every run because of the cold
  edge.
- `save_fields` records the viscosities.

### Added
- `HLLE_JUMP_ON_STRESS[]` in 1+1D and 2+1D, see docs/regulators.md. The default reproduces earlier results.
- Tests of the charm solvers and of the evolved second moment in 2+1D. Four checks that could not fail now can.

### Changed
- README, documentation, comments, examples and figures rewritten. Examples 10 and 11 in 2+1D are gone, and the
  2+1D examples use the standard momentum anisotropy.

## 0.1.0

### Corrections before the release *(changes outputs)*
- 1+1D: ∂_τu^r in the relaxation was about 4 % of its value. `HYDRO_LEGACY_DTAU_UR[] = true` gives the old arithmetic.
- 1+1D: the first radial cell was treated as if it were on the axis. `FIVO_AXIS_CELL_EXACT=0` gives the old arithmetic.
- 1+1D: SSPRK3 was first order, and π was set to zero on every other step in charge-free fluids at rest.
- 2+1D: the consistent first moment had the wrong sign, and the second moment lacked the projector on its derivative.
- τ_n was too short by the degeneracy of the charm quark.
