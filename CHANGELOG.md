# Changelog

Notable changes to fenicsx-beat. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). It starts after 0.16.1; earlier
releases are not listed.

## Unreleased

### Added

- `[activation]` in the config says how the tissue is activated, and its `[[activation.source]]`
  tables where and when. `method` is `"stimulus"` (a current in the PDE from the sources),
  `"eikonal"` (reaction-eikonal: a foot current in the cells at the times of an eikonal solve from the
  sources, with the velocities of `[activation.eikonal]`) or `"prescribed"` (the cell model's own
  stimulus, at the times of the field `times`). `start` and `period` hold for all three. The physics
  hash holds the sources and the keys the method reads.
- `activation.file` names a file with the sources (`[[source]]`, `[eikonal]`) instead, for configs
  that share them.
- Six types of source, each with a `time`: `box`, `point`, `marker`,
  `random_endocardial`, `durrer` (the endocardial activation of `EndocardialActivation`) and `field`
  (each point at the time a field gives).
- `beat activation` computes the activation times that `method = "eikonal"` or a `durrer` source needs
  into the output folder, or beside `activation.file` (`activation-<hash>.h5`, so that configs that
  share the recipe but not the mesh or the method keep their own). `beat run` does so too when they are missing or
  out of date; `beat run --no-prepare` and `--restart` refuse them instead. A restart also refuses
  times that were prepared again and differ from those its run started with.
- `[solver.pde] type = "none"` steps the cells without diffusion, for `"eikonal"`,
  `"prescribed"` or the cell model's own stimulus.
- The `unit` of a `[fields.<name>]` table or of a geometry file's field is applied to a field of
  activation times (`s` is converted to ms). Other fields are not converted, as before.
- `beat run` warns when the cell model's own stimulus is on beside a PDE stimulus or `"eikonal"`: it
  fires all cells at once and hides the activation.

### Removed

- **Breaking:** the `[[stimulus]]` tables of the config. They are refused with a message that points
  to `[activation]`; the CLI guide shows a config before and after. `amplitude`, `duration`, `start`
  and `period` move to `[activation]` and are the same for all sources, and the rest moves to an
  `[[activation.source]]`. A run started with `[[stimulus]]` can be neither restarted nor post-processed with
  this version. A config without a PDE stimulus keeps its physics hash.
- `num_pulses`: a finite train is one source per pulse, each with its `time`, and no `period`.

### Fixed

- `[ep.conductivity] calibrate` switches the cells' own stimulus off on the calibration slab. A
  config with it on (the default of ToR-ORd and ten Tusscher) fired the whole slab at once, which
  spoiled the measured velocities; such a config is calibrated again and gets other, correct
  conductivities. `--restart` refuses a run that recorded other conductivities than it gets now:
  start it again. For a cell model whose stimulus parameters beat does not know, a warning says so.
- Two stimuli on cells, such as two boxes, in one run no longer end it with an `AssertionError`.
- A marker that tags nothing in the mesh is refused. A stimulus on it did nothing, without a word.
- Names chosen by the user or the cell model (parameters, regions, fields, points, electrodes) keep
  their case in `--set` and `BEAT_*` variables. One that differed from a config key only in its case
  was changed to that key: the parameter `bcl` became `BCL`.

## 0.17.2 (2026-12-15)

### Added

- `[geometry] type = "file"` reads one cardiac-geometriesx geometry file (`path`) and, optionally,
  the `recipe` it is built from. With a recipe, `beat geometry` and `beat run` build the file when
  it is missing or out of date, and `beat run --no-prepare` refuses a missing or stale file instead
  (`beat post` never builds); the error names the file, the recipe and `beat geometry`. The
  mesh unit comes from the file: `geometry.unit` defaults to it, and a differing value gives a
  warning and the file's unit is used wherever the mesh unit matters. The physics hash holds the
  resolved recipe and the hashes of its inputs, or the file's sha256 without a recipe, and
  `geometry.unit` when the file records no unit.
  `build_geometry` takes `prepare=True`.
- `[fields.<name>]` tables (`file`, `name`, `element`, and optionally `unit`, `values` and
  `description`) name fields by file. A field is found by name in the table or in the geometry
  file; the table wins, and the choice is logged. A field with a `values` legend (a categorical
  field) is refused if it holds a value outside the legend.
- `[cell.layers] source = "field"`, `field = "<name>"` takes each node's cell region from a
  categorical scalar P1 field, the regions named by its legend. `source = "cell_tags"` takes
  them from the geometry's cell tags, named after their markers. A region named in
  `[cell.regions]` must exist, which for these two is checked when the mesh is read.
- `[solver.ode] backend = "c"` steps the cell model with beat's compiled C code, and `threads`
  sets the OpenMP threads (more than one needs the C backend and OpenMP). Neither is physics, so a
  restart may change them; the steady-state pacing stays numpy. It is refused with
  `cell.stiff_states`.
- `[ep.conductivity] calibrate = {longitudinal, transverse, start, rtol}` tunes the conductivities
  to the wanted conduction velocities with `calibrate_conductivities` on a slab with the mesh's
  resolution: cubes as large as those of a structured mesh of the run's cell type with its mean
  edge length (about 0.78 times the mean edge length for tetrahedra). The result is cached in
  `<output.folder>/calibration/<hash>.json` (kept by `--overwrite`) and recorded in S/m as the
  attributes `conductivity` of `results.h5`, from which `beat post` reads it (it never calibrates).
  It is refused beside `preset` or `sigma_*`. The slab shares the run's `dx`, `dt`, `C_m`, `chi`,
  cell model and scheme, and is otherwise beat's default (3-D, Strang, theta = 0.5, consistent
  mass); a run that differs there gets a warning naming each difference.
- `beat validate-config` also refuses a missing geometry file (unless its recipe exists), fields
  file or ECG electrode file.
- `[postprocess.ecg]` takes `conductivity = "monodomain"` (default, the run's monodomain tensor)
  or `"identity"` (the unit tensor, a
  scaled potential), and its electrodes from the inline table, from a `file` (CSV, with optional
  `names`; its `unit`, by default the mesh unit, must be m, cm or mm) or from the geometry's own
  electrodes (a `file` or `folder` geometry). On a 2-D mesh the inline table gives 2-D positions,
  and a file or the geometry 3-D ones with z = 0. A config with electrodes nowhere is refused.

### Changed

- **Breaking:** `[cell.layers]` takes `source` in place of `method`. `method = "transmural"` is
  `source = "rule"`, `rule = "transmural"` (the same keys otherwise), `method = "cell_markers"`
  with its `map` is `source = "cell_tags"`, and `method = "none"` is no `[cell.layers]` at all.
  The old spelling is refused with the new one in the message. A config with transmural layers
  has a new physics hash, so a run started under 0.17 with one cannot be restarted; a config
  without layers keeps its hash.
- `beat.units.ureg` is pint's application registry (`pint.get_application_registry()`), shared
  with fenicsx-pulse, so a quantity made with one library's registry works with the other's.
- The `cli` extra requires `cardiac-geometriesx>=0.25.0`, the first release with `build`,
  `recipe.up_to_date`, `Geometry.electrodes` and `electrodes.read_electrodes`.
- `build_simulation` builds the geometry before the cell model, so a refused `--no-prepare` run
  leaves no output folder. A config with both a bad cell model and a bad geometry now reports the
  geometry first.

## 0.17.1 (2026-12-09)

### Added

- `BaseModel.update_matrix()` reassembles a PDE model's system matrix (and
  `MonodomainModel`'s right-hand-side matrix) from the current values of its coefficients, the
  conductivities and the capacitance; the preconditioner is set up again at the next solve. It is
  timed as `pde_update_matrices`, as a change of time step is. Otherwise the matrices are
  assembled only at construction, when the time step changes and on a restart, while the parts
  assembled every step (`BidomainModel`'s right-hand side, and `MonodomainModel`'s with
  `rhs_matrix` False) read a changed coefficient at once, so call it as soon as a coefficient
  changes. On `BidomainModel` it also solves the old extracellular potential again from the
  old transmembrane potential before the next step, as before the first one, so that it
  satisfies the elliptic equation with the new conductivities. On a restart, restore the
  coefficients to their values at the checkpoint before `SplittingSolver.load_restart`, which
  reassembles when given the PDE's metadata (`metadata["pde"]`); no call is needed after it
  (without that metadata, call it after).

### Changed

- The `docs` extra (and so `dev` and `all`) no longer installs `dolfinx-external-operator`, which
  does not support dolfinx 0.12 yet. CI no longer installs it either, so its tests skip, and the
  documentation shows the two external-operator demos without running them. Install it yourself
  with `fenicsx-beat[external_operator]` on dolfinx 0.11.

## 0.17.0 (2026-12-08)

### Changed

- `beat.MonodomainModel` solves its PDE by conjugate gradients preconditioned by hypre's
  BoomerAMG by default, in place of an LU factorization (MUMPS):
  `MonodomainModel.default_parameters()` is now
  `{"ksp_type": "cg", "pc_type": "hypre", "pc_hypre_type": "boomeramg", "ksp_rtol": 1e-8,
  "ksp_initial_guess_nonzero": True}`. On a biventricular EP mesh of 207 657 vertices a step took
  five CG iterations and was faster than LU (43 against 52 ms); on one of 28 629 vertices
  activation times moved by at most 2.7e-4 ms, and on the test slab by 1.1e-6 ms. `ksp_rtol` is 1e-8 because PETSc's default,
  1e-5, is too loose for activation times.
- On the command line, `solver.pde.linear_solver` defaults to `"iterative"` for the theta PDE.
  The Irksome PDE keeps `"direct"`.
- `beat.BaseModel`, `beat.BidomainModel` and `beat.IrksomeMonodomainModel` keep LU: the
  bidomain's blocked system with a zero-mean multiplier is indefinite, and a multi-stage Irksome
  tableau gives a non-symmetric system, neither of which CG can solve.
- A PETSc built without hypre is refused when the model is built (`RuntimeError`), rather than at
  the first solve; the message names both ways back to LU.
- `linear_solver` is part of the physics hash, so a run started with beat <= 0.16 that relied on
  the default cannot be restarted, or post-processed with `beat post`, by a config that relies on
  the new one. beat refuses and names the key to add: `linear_solver = "direct"` under
  `[solver.pde]` (or `--set solver.pde.linear_solver="direct"`).
- To get LU back: in Python, pass
  `params={"petsc_options": MonodomainModel.default_parameters("direct")["petsc_options"]}`;
  on the command line, set `linear_solver = "direct"` under `[solver.pde]`.
- A `[solver.pde]` table with no `type` is the theta PDE, so
  `--set solver.pde.linear_solver="direct"` works on its own.

- On the command line, `solver.petsc_options` (and `--petsc-options`) that choose a `ksp_type`
  other than the default's no longer inherit the default's `ksp_initial_guess_nonzero`, and
  those that choose another `pc_type` no longer inherit `pc_hypre_type` or
  `pc_factor_mat_solver_type`, unless they set them too. So
  `{ ksp_type = "preonly", pc_type = "jacobi" }` for explicit diffusion works over the iterative
  default. Repeating the default's own type keeps them: `ksp_type = "cg"` with another
  `ksp_rtol` keeps the warm start.
- On the command line, a `pc_type` of `"lu"` or `"cholesky"` uses MUMPS unless
  `pc_factor_mat_solver_type` is set, as the direct default does, so
  `--petsc-options "-ksp_type preonly -pc_type lu"` runs in parallel over the iterative default
  (PETSc's own LU cannot factor a matrix distributed over several ranks).
- A linear solve in a PDE model's step that does not converge is logged as a warning, with
  PETSc's reason and the iteration count.

### Fixed

- Each PDE model (`MonodomainModel`, `BidomainModel` and `IrksomeMonodomainModel`) gives its
  linear solver a PETSc options prefix of its own, so one model's options cannot reach another
  model's solver. Before, every model of a class shared one prefix, and the options dolfinx leaves
  in PETSc's database under it were read by the next model built. Other solvers in beat (the
  ECG, `utils.expand_layer*`, the Irksome ODE solver) are unchanged.
