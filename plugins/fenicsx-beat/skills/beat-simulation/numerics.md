# Numerics: scheme, splitting, time step, mesh, backends

Background and evidence: https://finsberg.github.io/fenicsx-beat/docs/math_background.html
("Choice of cell scheme"), the CLI guide https://finsberg.github.io/fenicsx-beat/docs/cli.html
("Cell schemes and splitting") and the
[verification demo](https://finsberg.github.io/fenicsx-beat/demos/verification.html).

## Defaults (beat 0.17 and later)

| Setting | CLI | Python |
|---|---|---|
| Cell scheme (gotranx) | `cell.scheme = "rush_larsen_2"` | the scheme you generate the model code with, e.g. `gotranx.schemes.Scheme.rush_larsen_2`; `beat.c_backend.from_ode` defaults to `rush_larsen_2` |
| Splitting | `solver.splitting = "strang"` | `beat.SplittingSolver(pde, ode)` is Strang |
| Merged half-steps | `solver.merge_half_steps` defaults to true for Strang | off; `merge_half_steps=True` opts in, then call `solver.synchronize()` before reading or saving the state |
| PDE time stepping | `solver.pde.theta = 0.5` (Crank–Nicolson) | `theta` 0.5 in the PDE model's parameters |
| Linear solver | `solver.pde.linear_solver = "iterative"` (CG + BoomerAMG, `ksp_rtol` 1e-8, warm start; the Irksome PDE keeps `"direct"`) | `beat.MonodomainModel` is iterative (`MonodomainModel.default_parameters()`); `BidomainModel` and `IrksomeMonodomainModel` keep LU |
| Mass matrix | `solver.pde.lump_mass = false` (consistent) | `lump_mass` False in the PDE model's parameters |

Why these defaults: `rush_larsen_2` is second order, costs about what `generalized_rush_larsen` costs,
was more accurate in beat's single-cell tests at typical time steps (clearly for TP06; similar RMS
error but a smaller maximum error for ToR-ORd), and steps the non-gating states with an
explicit Runge–Kutta step, which preserves linear invariants of those states. Strang splitting with a
second-order cell scheme and theta 0.5 is second order in time; merging the half-steps keeps second
order at the cost of one ODE step per time step. CG + BoomerAMG with a warm start took five
iterations a step on a biventricular EP mesh of 207 657 vertices and was faster than LU there; on one
of 28 629 vertices its activation times were within 2.7e-4 ms of LU's. `ksp_rtol` is 1e-8 because
PETSc's default, 1e-5, is too loose.

## When to deviate

- **Non-finite values or oscillations at the wanted dt** → `rush_larsen_2` steps $v$ explicitly. Halve
  `solver.dt`, or switch to `cell.scheme = "generalized_rush_larsen"` (exponential update for every
  state, more robust) with `solver.splitting = "godunov"` (first order, cheapest).
- **Reading $v$ after every step** (activation tracking, probes every step, in Python) → plain Strang
  (no merging): with merging, the state between synchronizations is half a step off.
- **Reproducing results from beat 0.13 or earlier** → `cell.scheme = "generalized_rush_larsen"`,
  `solver.splitting = "godunov"` and `solver.pde.linear_solver = "direct"` (the old defaults).
- **Restarting a run of beat 0.16 or earlier that relied on the default solver** →
  `solver.pde.linear_solver = "direct"` (`linear_solver` is in the physics hash; beat's refusal
  names it).
- **Lumped mass matrix** (`solver.pde.lump_mass = true`; Python: `params={"lump_mass": True}`; P1
  only, not with the Irksome PDE) is an option in two cases:
  - **Comparing with openCARP or CARPentry**, which lump by default: like-for-like setups.
  - **Explicit diffusion** (`solver.pde.theta = 0`): the system matrix is then diagonal, so solve it
    with `solver.petsc_options = { ksp_type = "preonly", pc_type = "jacobi" }`; the PDE step then
    costs about one matrix-vector product (beat > 0.15). Explicit diffusion
    is only stable for small dt (∝ h²·C_m/M); lumping raises that limit about fivefold (Niederer
    slab, h = 0.2 mm: 0.068 ms lumped, 0.014 ms consistent), so check dt against the mesh.

  Otherwise keep the consistent default: with an implicit PDE step lumping barely changes the cost,
  and on coarse meshes it delays activation (Niederer et al. 2011, Section 6).
- **Stiff states** (a few very fast gates) → `cell.scheme = "hybrid_rush_larsen_2"` (second order) with
  `cell.stiff_states`; the first-order `hybrid_rush_larsen` triggers the Strang order warning.
- **Cell step cost** → `solver.ode.backend = "c"` steps the cell model with beat's compiled C code
  (needs a C compiler; agrees with numpy to round-off, not physics), and `solver.ode.threads` > 1
  adds OpenMP threads (needs `backend = "c"`; same result for any count). Not with `cell.stiff_states`.
- **First-order scheme with Strang** → the CLI warns: Strang is only second order with a second-order
  cell scheme and theta 0.5.

## Time step

- Physiological models (TP06, ToR-ORd): `solver.dt` 0.01–0.05 ms is typical; most templates use
  0.05 ms, `pvc` and `pace_train` (TP06 on a cable) 0.01 ms.
  FitzHugh–Nagumo / Mitchell–Schaeffer tolerate larger steps (0.1 ms), but check.
- Check convergence by halving dt on a short run and comparing activation times or $v$ traces.
- Stimulus duration and start should be multiples of dt (or several dt long).

## Mesh size

- The upstroke front is well under 1 mm wide in tissue. A mesh that does not resolve it gives a wave
  that is too slow; far too coarse and the wave does not propagate at all.
- Physiological models with literature conductivities: about 0.1–0.25 mm for converged conduction
  velocity (the Niederer benchmark compares 0.1, 0.2 and 0.5 mm). Whole hearts at that resolution
  need clusters.
- Whole hearts in the demos: about 1 mm with conductivities calibrated for that mesh
  (`scripts/durrer_activation_full.py`), or 3 mm with calibration for a quick look (the Durrer demo).
- Coarser meshes (0.5–1 mm and above): calibrate the conductivities so the wave has the wanted speed
  on that mesh (`beat.conduction_velocity.calibrate_conductivities`; in the CLI
  `ep.conductivity.calibrate = { longitudinal = "0.6 mm/ms", transverse = "0.3 mm/ms" }`, cached
  per mesh size), or use reaction-eikonal (`activation.method = "eikonal"`), which is built for coarse
  meshes.
- Always check propagation in a smoke run, and say which mesh size the result is valid for.

## Conductivities and units

- CLI presets: only `ep.conductivity = { preset = "Niederer" }` and
  `ep.conductivity = { preset = "Bishop" }`. Otherwise give explicit intra-/extracellular
  longitudinal and transverse values (`sigma_il`, `sigma_it`, `sigma_el`, `sigma_et`), combined into
  the monodomain $M$ by harmonic mean. For an orthotropic $M$ add the sheet-normal pair
  (`sigma_in`, `sigma_en`; the transverse pair then acts along the sheets), or
  `calibrate.normal = "0.17 mm/ms"`; the sheets come from the geometry (`s0`, `n0`), or from
  `geometry.fibers.sheet` for axis fibers. In Python: `g_in`/`g_en` with `s0` in
  `beat.conductivities.define_conductivity_tensor`, and `target_normal` in
  `calibrate_conductivities`. Python has more sets (e.g. Potse, Neic2017_wedge) via
  `beat.conductivities.default_conductivities`; copy their values into `sigma_*` to use them in the
  CLI.
- $\chi$ (`ep.chi`, e.g. `"1400 cm**-1"`) and $C_m$ (`ep.C_m`, e.g. `"1 uF/cm**2"`) scale the PDE;
  `activation.amplitude` is a current density: `"uA/cm**3"` for a source that is a volume, `"uA/cm**2"`
  for a marker on facets. Keep the mesh unit (`geometry.unit`)
  consistent.

## Backends for the cell-model step

| Backend | When |
|---|---|
| NumPy (gotranx Python code), default | everything; simplest |
| Numba | single-cell runs (`beat.single_cell` uses it when available) |
| Compiled C (`beat.c_backend.from_ode`), optional OpenMP | large meshes where the ODE step dominates; also the half of a split model with missing variables (`from_ode(ep)`, then `DolfinODESolver(missing_variables=..., num_missing_variables=...)`; rows in the order of the gotranx ODE's missing variables, `fun.missing_index(name)` gives a row; not with `DolfinMultiODESolver`) |
| Irksome (`beat.IrksomeODESolver`, `beat.IrksomeMonodomainModel`) | fully implicit Runge–Kutta, stiff problems, studies of time stepping |
| dolfinx-external-operator (`beat.ExternalOperatorODESolver`) | the cell step expressed as a UFL external operator |

## MPI and performance

- `mpirun -n N beat run config.toml` or `mpirun -n N python script.py`; results do not depend on N
  beyond round-off and the solvers' tolerances (eikonal times: about 1e-6 ms; chaotic problems such as spiral breakup can still diverge).
- Generate a gmsh-based geometry once (`beat geometry config.toml`, serially) before a parallel run.
- A `random_endocardial` source picks other points on another number of ranks. Two configs that name
  the same `activation.toml` share its `activation.h5`: give a sweep over the mesh or the method one
  recipe file per variant.
- `beat post` can run on any number of ranks, independent of the run.
- `output.performance = true` writes a timing summary (`performance.json`).
- The PDE's default solver, CG + algebraic multigrid (`solver.pde.linear_solver = "iterative"`),
  scales better than the direct solver and takes about five iterations a step with its warm start.
  `"direct"` (MUMPS LU; Python: `params={"petsc_options":
  beat.MonodomainModel.default_parameters("direct")["petsc_options"]}`) suits small meshes, a
  comparison with a direct solve, and a PETSc built without hypre, which beat refuses for
  `"iterative"` when the model is built.
