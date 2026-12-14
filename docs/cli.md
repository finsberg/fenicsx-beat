# Command line interface

`fenicsx-beat` ships a `beat` command line tool that runs a tissue-level monodomain simulation
(and its postprocessing) purely from a `config.toml` file, so routine runs — including batch/array
jobs on an HPC cluster — don't need a Python script. This page covers installation, the workflow,
the commands and override mechanisms, the output folder layout, and the built-in templates. See
also [Running on a cluster](cli_cluster.md) and the generated [configuration
reference](cli_reference.md).

```{note}
The CLI drives one cell model per simulation from one `.ode` file, the same everywhere or with
per-region parameters (`[cell.layers]` and `[cell.regions.<name>]`, [below](#fields); see also the
[config reference](cli_reference.md)). Per-region *different* `.ode` files, and changing
ODE parameters at specific times during a run (`parameter_schedule`), are future work; the
[demos](../demos/index.md) that need them (e.g. [pvc.py](../demos/pvc.py),
[pace_train.py](../demos/pace_train.py)) are not fully reproducible via `config.toml` yet — see the
[templates table](#templates) below for the exact deviations.
```

## Installation

The CLI's dependencies (`pydantic`, `pydantic-pint`, `cardiac-geometriesx`, `gotranx`,
`io4dolfinx`, ...) are bundled in the `cli` extra:

```bash
pip install "fenicsx-beat[cli]"
```

Visualization from `beat post` additionally needs `pyvista` (e.g. via `pip install
"fenicsx-beat[docs]"`, or just `pip install pyvista`); it's optional and silently skipped with a
log warning if not installed.

```{warning}
If your config uses `solver.pde.type = "irksome"` / `solver.ode.type = "irksome"`, install the
`irksome` extra too -- but **not** straight from PyPI: `irksome[dolfinx]` on PyPI ignores
`backend="dolfinx"` and imports `firedrake` regardless. Install the `git+` version instead:

    pip install "irksome[dolfinx] @ git+https://github.com/firedrakeproject/Irksome.git"

Without it, any config that needs it fails fast with an install hint before doing any mesh/MPI
work; it does *not* fail silently.
```

## Quick start

```bash
beat init case/config.toml --template slab   # write a starter config (+ its .ode file)
beat validate-config case/config.toml        # parse + validate, print the resolved config
beat geometry case/config.toml               # generate/cache the mesh, then stop
beat run case/config.toml                    # run the simulation
beat post case/config.toml                   # activation times, pseudo-ECG, VTX, PNG/GIF
```

`beat init --template NAME` copies `NAME`'s `config.toml` (and any companion files, e.g. its
`.ode` model) from the package's built-in templates -- see the [templates table](#templates) for
the full list, one per row. Without `--template`, it defaults to `slab`, a thin box of tissue
stimulated at one end (the simplest possible geometry, good for checking the CLI wiring itself)
with `geometry.type = "box_slab"` -- a structured tetrahedral box built directly by `beat` in
memory on every run (cheap; nothing is written to disk), no `gmsh`/mesh-generation tool of your own
needed. `beat init --template lv_endocardial`/`ukb_atlas` instead generate a real gmsh mesh
(as do `geometry.type = "slab"`/`"lv_ellipsoid"`/`"biv_ellipsoid"`/`"ukb"` in general, via
`cardiac-geometriesx`, and `ukb-atlas` for the last one), which can take from seconds to minutes
depending on resolution. `beat geometry` (also run implicitly by `beat run` and `beat post`)
generates such a mesh once and reuses it on every later invocation: it is cached in its own
subfolder `geometry.folder/<hash>/`, keyed on a hash of the `[geometry]` section (everything except
`folder` and `unit`). Changing a geometry parameter therefore creates a *new* subfolder next to the
old one rather than replacing it, and `beat` never deletes `geometry.folder` itself or anything in
it that it didn't create -- `geometry.folder = "."` (the config's own directory) is safe. Delete
stale `<hash>/` subfolders by hand when you no longer need them. Run `beat geometry` on its own
first if you just want to warm that cache (e.g. on a cluster login node, see [Running on a
cluster](cli_cluster.md)); it logs the subfolder it used.

`geometry.type = "folder"` is the other case: point `folder` at a mesh you (or `geox`, or another
`cardiac-geometriesx`-compatible tool) already generated externally -- `beat` then only *loads* it,
via `cardiac_geometries.geometry.Geometry.from_file`, from the folder's `geometry.h5` (or its
`geometry.bp`, which `cardiac-geometriesx` wrote by default before 0.24). The file holds the mesh,
its tags, the names of the tags and the fibres.

`geometry.type = "file"` names one geometry file (`path`) and, optionally, the cardiac-geometriesx
`recipe` it is built from. With a recipe, `beat geometry` and `beat run` build the file when it is
missing or out of date with the recipe (or with a file the recipe reads), and reuse it otherwise;
`beat run --no-prepare` and `beat post` build nothing and refuse a missing or stale file, naming
`beat geometry`. Without a recipe the file must exist. The file records its own length unit, which
is the mesh unit everywhere (stimulus and conductivity scaling, the ECG electrodes): a differing
`geometry.unit` only gives a warning. A file that records no unit takes `geometry.unit`, which
is then part of the physics hash. With a recipe the physics hash follows the recipe and the
files it reads, not the built file or the paths.

The points in `[postprocess.points]` are where `beat post` reports activation times; the
pseudo-ECG's electrodes go in `[postprocess.ecg.electrodes]` instead (see
[Pseudo-ECG](#pseudo-ecg)). A point outside the mesh has no activation time: `beat post` records
`null` for it (with a log warning), which is distinct from the `-1.0` it uses for a point that's
inside the mesh but simply hadn't activated by the end of the recorded run. Also note that
`postprocess.activation_threshold` is in the cell model's own units for `v`: a real ionic model's
`v` is in mV (so a physiological threshold is around `0.0`), while a normalized two-variable model
like Mitchell-Schaeffer (used by a couple of templates, e.g. `irksome_model_gotranx`) has `v`
roughly in `[0, 1]`, so its threshold should be something like `0.5` instead.

(fields)=
## Fields and cell regions

A field is a scalar function on the mesh, such as a cell type. It
is found by name: a `[fields.<name>]` table in the config, or, without one, a field of that name
in the geometry file. The table wins, and the log says which one was used.

```toml
[fields.celltype]
file = "celltype.h5"        # an io4dolfinx function file, relative to the config
name = "celltype"           # the field's name inside the file
element = "P_1"             # a region field is a scalar P1 field
values = { endo = 0, epi = 1, mid = 2 }   # optional legend: a categorical field
description = "ToR-ORd cell type"         # optional; `unit` too: informational, not applied
```

A table needs at least one of `unit`, `values` and `description`. `unit` and `description` say
what the field is and change nothing: the values are not converted, and `description` is not part
of the physics hash, so editing it does not stop a restart. A field with a `values` legend is
categorical, and a value outside the legend refuses the run.

The cell model can differ between regions. `[cell.layers]` says where each node's region comes
from, and `[cell.regions.<name>]` gives a region parameters on top of `[cell] parameters`.
Without `[cell.layers]` the tissue is one region, and `[cell.regions]` is refused.

```toml
[cell.layers]
source = "field"            # the regions are the names of the field's legend
field = "celltype"

# or a rule: endo, mid and epi by the distance from the endo- and epicardium
# [cell.layers]
# source = "rule"
# rule = "transmural"
# endo_size = 0.3
# epi_size = 0.3

# or the geometry's cell tags, the regions named after their markers (here they would have to
# be named endo, epi and mid)
# [cell.layers]
# source = "cell_tags"

[cell.regions.endo]
parameters = { celltype = 0 }
[cell.regions.epi]
parameters = { celltype = 1 }
[cell.regions.mid]
parameters = { celltype = 2 }
```

A region field must be a scalar P1 field with a legend; a region a `[cell.regions]` table names
must exist, which for a field or the cell tags is checked when the mesh is read. With
`cell.steady_state`, each region is paced once, cached as `init_states/<region>_<hash>.npy`.
The cell tags must cover every cell.

beat 0.17's `[cell.layers] method = "none" | "transmural" | "cell_markers"` is refused with the
new spelling, and so is a cell parameter given as a table, such as `{ field = "celltype" }`.

## Commands

`validate-config`, `geometry`, `run` and `post` all take a config path and accept repeatable
`--set KEY=VALUE` overrides. `init` takes an optional config path (default `config.toml`) but no
`--set` (there's no existing config to override yet). `version` takes neither -- it only prints
version numbers. The global `-v/--verbose`, `--log-all-cpus` and `--dry-run` flags are accepted
by every subcommand, either before or after the subcommand name: `beat -v run config.toml` and
`beat run config.toml -v` are equivalent.

| Command | Behaviour |
|---|---|
| `beat init [config.toml] [--template NAME] [--force]` | Write a starter config from a template (default: `slab`); `--force` overwrites existing files. |
| `beat validate-config config.toml` | Parse + validate + print the resolved config, and check that its input files exist (`cell.ode_file`, a file geometry's `path` or `recipe`, each `[fields.*]` `file`, `postprocess.ecg.file`). Builds nothing (no mesh, no MPI-collective work). |
| `beat geometry config.toml` | Generate (or load) the geometry and stop. For a generated type the mesh is cached in `geometry.folder/<hash>/` and reused across the other commands and reruns. |
| `beat run config.toml [--restart] [--overwrite] [--no-prepare] [--output-folder P] [--petsc-options "..."]` | Run the simulation. |
| `beat post config.toml [--output-folder P]` | Activation times, the pseudo-ECG (with `[postprocess.ecg]`, see [Pseudo-ECG](#pseudo-ecg)), VTX conversion and visualizations from `results.h5`. |
| `beat version` | Versions of beat, dolfinx, mpi4py, petsc4py. |

`beat --dry-run <command> ...` (e.g. `beat --dry-run run config.toml --set 'solver.dt="0.02 ms"'`)
logs the raw, argparse-parsed arguments and exits -- it does **not** load the TOML file or resolve
`--set`/env overrides, so it can't catch a config or override mistake, only confirm which flags
argparse itself accepted. To actually check that a config (with its overrides applied) parses and
validates, use `beat validate-config` instead, which does load and resolve everything and prints
the fully resolved result.

(exit-codes)=
### Exit codes

- `0` success.
- `1` a configuration/validation error (`ConfigError`), a command-line usage error (unknown flag,
  missing argument), or a missing `cli` extra (the error names the `pip install
  "fenicsx-beat[cli]"` fix).
- `2` a runtime failure: a solver failure (e.g. a non-finite transmembrane potential), or any
  other unexpected error (mesh generation, I/O, ...). It is logged as a one-line error; run with
  `-v` for the full traceback.

`beat run` builds the whole simulation -- cell model, geometry, markers, stimuli, solvers -- before
it touches the output folder, so a failure during that setup leaves the output folder exactly as it
was (no `run.json`, and with `--overwrite` the previous results are *not* deleted). Only once the
run has started does a failure set `run.json: status = "failed"` (with the error message). Not
every `ConfigError` is caught at the same point, though all of them are caught before the actual
PDE/ODE solve loop (except a restart checkpoint that doesn't match, which is found when it's
loaded):

- Bad TOML, wrong units, an unknown TOML key or geometry/stimulus/solver `type`, a missing
  `cell.ode_file`, an unknown `cell.scheme`, or a `cell.parameters`/`cell.regions.*.parameters` name
  the generated cell model doesn't have -- all reported before any mesh is built or loaded (the
  cell-model code is generated from `cell.ode_file` itself and doesn't need a mesh).
- Marker names (`[[stimulus]]`, `cell.layers`) and fiber availability (`fibers = "from_geometry"`
  needing an `f0` from the geometry) can only be checked once the mesh has actually been built or
  loaded, since they *are* properties of that mesh -- so these are reported early in `beat run`,
  right after the geometry step, but not before it.

For a **generated** geometry (`slab`/`lv_ellipsoid`/`biv_ellipsoid`/`ukb`), building the mesh itself
can be by far the most expensive part of that early setup -- run `beat validate-config` (parse-time
checks only, no mesh) and then `beat geometry` (builds/caches the mesh once, cheaply reused by every
later command) before submitting a long or queued job, so that if a marker/fiber-config mistake
*is* still there, `beat run` fails within seconds against the already-cached mesh, rather than after
regenerating it inside the timed job.

### Cell schemes and splitting

`cell.scheme` names the gotranx scheme that steps the cell model (`beat` lists the valid names if
you give a wrong one). `rush_larsen_2`, `generalized_rush_larsen_2` and `hybrid_rush_larsen_2`
are second order in time (the default is `rush_larsen_2`); the others, such as `explicit_euler`, `rush_larsen`, `generalized_rush_larsen`
and `hybrid_rush_larsen`, are first order. The `hybrid_*` schemes apply the
exponential update only to the states listed in `cell.stiff_states`; setting `cell.stiff_states`
with any other scheme is an error, as is naming a state the model does not have or naming one
twice. The order does not matter (`beat` sorts the list). A `hybrid_*` scheme with no
`cell.stiff_states` steps every state explicitly; `beat validate-config` and `beat run` warn about
it.

`rush_larsen_2` steps `v` explicitly, so it can need a smaller `solver.dt` than
`generalized_rush_larsen`; if a run produces non-finite values, reduce `solver.dt` or set
`cell.scheme = "generalized_rush_larsen"`.

`solver.splitting` chooses the operator splitting: `"strang"` (default, second order) or
`"godunov"` (first order). Strang splitting is only second order when both sub-steps are: a
second-order `cell.scheme` and `solver.pde.theta = 0.5` (the default). `beat validate-config` and
`beat run` warn when `splitting = "strang"` is combined with a first-order sub-step (the Irksome
backends are not checked: their order depends on the tableau). `solver.theta` is the deprecated
name: `1.0` means `"godunov"`, `0.5` means `"strang"`.

With `splitting = "strang"`, `solver.merge_half_steps` (default `true` for Strang, `false` for
Godunov; `true` with Godunov is an error) merges each step's closing ODE half-step
with the next step's opening one: still second order, at Godunov's cost of one ODE step per time step,
but with a larger error than plain Strang splitting at the same `solver.dt` (and a smaller one at the
same cost). `beat run` synchronizes the state before every save and checkpoint, so saving every
step gives plain Strang splitting, and with merging the results depend (at truncation-error level)
on `output.save_every` and `output.checkpoint_every`. Changing `merge_half_steps` between a run and
its restart is refused.

```{admonition} Changed in 0.14
:class: warning
The defaults changed in beat 0.14: `cell.scheme = "rush_larsen_2"`, `solver.splitting = "strang"`
and `solver.merge_half_steps = true` (for Strang). A run started with beat <= 0.13 that relied on
the old defaults cannot be restarted, or post-processed with `beat post`, using a config that
relies on the new ones; beat refuses and names the keys to add to the config to keep the old
behavior: `scheme = "generalized_rush_larsen"` under `[cell]` and `splitting = "godunov"` under
`[solver]` (or `--set cell.scheme="generalized_rush_larsen"` and `--set solver.splitting="godunov"`),
and, for a 0.13 run that set `splitting = "strang"` explicitly, `merge_half_steps = false` under
`[solver]`.
```

```{admonition} Changed in 0.17
:class: warning
The default PDE solver changed in beat 0.17: `solver.pde.linear_solver = "iterative"` (conjugate
gradients preconditioned by hypre's BoomerAMG, `ksp_rtol` 1e-8, warm-started from the previous
step) for the theta PDE, in place of `"direct"` (MUMPS LU). The Irksome PDE keeps `"direct"`.
`linear_solver` is part of the physics hash, so a run started with beat <= 0.16 that relied on the
old default cannot be restarted, or post-processed with `beat post`, using a config that relies on
the new one; beat refuses and names the key to add: `linear_solver = "direct"` under
`[solver.pde]` (or `--set solver.pde.linear_solver="direct"`). A run started with beat <= 0.13
needs it beside the keys above. A PETSc built without hypre is refused when the model is built;
`linear_solver = "direct"` is then the way back.
```

(calibration)=
### Calibrated conductivities

On a coarse mesh the conduction velocity of the standard conductivities is wrong. With
`ep.conductivity.calibrate`, `beat run` tunes the conductivities until a plane wave in a slab has
the wanted velocities, with `beat.conduction_velocity.calibrate_conductivities`. The slab shares
with the run the element size, the time step, `C_m`, `chi`, the cell
model and its scheme. The rest is beat's default, not the run's: a 3-D slab of tetrahedra, Strang
splitting with plain half-steps, the theta PDE at theta = 0.5 and a consistent mass matrix. A run
that differs there (a lumped mass, Godunov splitting, another theta or PDE type, a 1-D or 2-D
mesh) gets a warning naming each difference, since its velocities may then miss the targets.
Merged Strang half-steps (the default with Strang) are second order too, and are not warned about.
The slab is made of cubes cut into six tetrahedra, as large as the cubes (or squares) of a
structured mesh of the run's cell type with the run's mean edge length: about 0.78 times the mean
edge length for tetrahedra, 0.88 times for triangles.

```toml
[ep.conductivity]
calibrate = { longitudinal = "0.6 mm/ms", transverse = "0.3 mm/ms", start = "Niederer", rtol = 0.02 }
```

`start` (`"Niederer"` or `"Bishop"`) is the conductivities the search starts from, and `rtol` the
accepted relative error of the velocities (a missed target gives a warning). The result is cached in
`output/calibration/<hash>.json`, keyed on everything it depends on, and kept by `--overwrite`; it
is recorded in S/m as the attributes `conductivity` of `results.h5`. `beat post` reads them from
there for the ECG and never calibrates, and refuses a `results.h5` without them. It cannot be
combined with `preset` or `sigma_*`. The calibration runs on rank 0 alone.

(c-step)=
### The compiled cell step

`solver.ode.backend = "c"` steps the cell model with beat's compiled C code in place of the numpy
step, which is much faster on a large mesh. `solver.ode.threads` sets the number of OpenMP threads
(more than one needs the C backend and an OpenMP compiler); the result does not depend on it.
`beat` refuses the C backend at the start when there is no C compiler, or no OpenMP for
`threads > 1`, and with `cell.stiff_states`. Neither option is physics, so a restart may change
them. The steady-state pacing of `cell.steady_state` stays numpy.

```toml
[solver.ode]
backend = "c"
threads = 4
```

(overrides)=
## Overrides

Config values can come from four places, in order of increasing precedence:

1. The TOML file itself.
2. Environment variables: `BEAT_<SECTION>__<KEY>`, e.g. `BEAT_SOLVER__DT="0.02 ms"`. The `BEAT_`
   prefix and `__` (double underscore) nesting delimiter are fixed, but the section/key names
   themselves are matched **case-insensitively** against the config schema, so `BEAT_EP__C_M` and
   `BEAT_ep__c_m` both resolve to `ep.C_m` (whose field name is mixed-case). Variables without
   `__`, such as `BEAT_C_CACHE` or `BEAT_OPENMP`, configure other parts of `beat` and are not
   config overrides; one that looks like a mistyped override (`BEAT_SOLVER_DT`) prints a warning.
3. `--set dotted.key=value` (repeatable). `value` is parsed as a TOML literal, the same way it
   would appear on the right-hand side of a `key = value` line in the file:
   - `--set 'solver.dt="0.02 ms"'` (a quantity is still a quoted string)
   - `--set ep.conductivity.sigma_il=0.2`
   - `--set 'postprocess.points.P1=[0,0,0]'`
   - List elements are addressed **by index**: `--set 'stimulus.0.start="10 ms"'` sets the first
     `[[stimulus]]` table's `start`.
   - Unknown keys are an error (`ConfigError`), never silently dropped.
4. Dedicated flags on `beat run`/`beat post`: `--output-folder` and (on `beat run`)
   `--petsc-options`.

`--output-folder` overrides `output.folder` and, unlike every path *inside* the config file,
resolves against the **current working directory** rather than the config file's directory --
handy for array jobs launched from one shared directory (see
[Running on a cluster](cli_cluster.md)).

`--petsc-options "-ksp_type cg -pc_type hypre"` merges into `solver.petsc_options` (parsed with
`shlex`, each `-key value` pair; a bare `-flag` becomes `True`). Negative numbers are accepted as
option *values*, not mistaken for the next flag, e.g. `--petsc-options "-ksp_rtol -1e-6"`.

Relative paths written *inside* the config file (`cell.ode_file`, `geometry.folder` for
`type = "folder"`, `geometry.path` and `geometry.recipe` for `type = "file"`, `output.folder`) resolve against **the config file's own directory**, not the
current working directory -- so `beat run /abs/path/to/config.toml` from anywhere still finds
`ode_file`/the mesh next to the config, which matters once a cluster job script `cd`s elsewhere
before running `srun beat run ...`.

Whatever the config resolves to after all four layers, it's written out in full to
`output/config.resolved.toml` at the start of every `beat run` -- the single source of truth for
"what actually ran".

pydantic-settings' `CliSettingsSource` is deliberately not used here (poor support for lists of
discriminated unions, and an unwieldy auto-generated `--help`).

## Output folder layout

`beat run` writes into `output.folder` (default `output`, relative to the config file):

```text
output/
  config.resolved.toml     # the fully resolved configuration of the (latest) run
  run.json                 # versions, n_ranks, start/end wall time, status: running/finished/failed
  output.log               # log file (output_all_cpus.log too when running on >1 rank)
  cell_model_<hash>.py      # gotranx-generated code for cell.ode_file (hash: file contents + scheme + stiff_states); kept by --overwrite
  init_states/<region>_<hash>.npy   # cached single-cell steady state (only if cell.steady_state is set); kept by --overwrite
  calibration/<hash>.json   # cached calibrated conductivities (only with ep.conductivity.calibrate); kept by --overwrite
  results.h5               # io4dolfinx: v (+ output.fields), every output.save_every; the calibrated conductivities (S/m) as the attributes "conductivity", which `beat post` reads
  restart.h5                # io4dolfinx: v and every ODE state, every output.checkpoint_every and at the end
  restart.json              # {"ep": {t, step, mesh, physics_hash, functions, state_names, solver}}: the latest complete checkpoint, the mesh group of restart.h5 holding it, and a hash of the run's physics (beat <= 0.7.2 wrote these keys at the top level, beat <= 0.17 no mesh; still read)
  performance.json          # timing summary (only with output.performance = true)
  post/                     # written by `beat post`, see below
```

`beat run` never writes VTX itself -- only the io4dolfinx files above, which are HDF5, written
with io4dolfinx's h5py backend whatever its default (`beat.cli.runner.IO_BACKEND`). `beat post config.toml`
reads `results.h5` (which can happen later, on any number of ranks, independent of how many ranks
the run itself used) and writes into `post/`. The config given to `beat post` must describe the
same physics as the run that wrote `results.h5` -- the same check as for `--restart` (below),
against the hash in `restart.json`, or, if the run stopped before writing its first checkpoint,
against `config.resolved.toml` (whose `[postprocess]` is not read). Only `[output]`,
`[postprocess]` and the run length may differ; anything else (e.g. an edited `geometry.dx`) is
refused with a `ConfigError` naming `config.resolved.toml` to compare with, rather than crashing
or silently producing wrong results.

```text
output/post/
  v.bp                       # results.h5 converted to VTX (ParaView), if postprocess.vtx (default true)
  activation_time.bp          # full-mesh local activation-time map (VTX)
  activation_times.json       # activation times at postprocess.points (null if a point is outside the mesh)
  voltage_final.png            # snapshot of v at the last saved time (needs pyvista)
  activation_time_map.png      # snapshot of the activation-time map (needs pyvista)
  voltage.gif                  # animation of v(t) over the whole run, if postprocess.make_gif (needs pyvista)
  ecg.csv                      # pseudo-ECG: time, then the potential at each electrode, if [postprocess.ecg]
  ecg.png                      # plot of ecg.csv (needs matplotlib)
  ecg_leads.csv                # time, then each lead, if postprocess.ecg.leads = "twelve-lead"
  ecg_leads.png                # the leads in the clinical 3x4 layout (needs matplotlib)
```

On more than one rank, the PNG/GIF previews show only rank 0's partition of the mesh (with a log
warning); the VTX files are always complete. Run `beat post` on a single rank for full previews.

(pseudo-ecg)=
### Pseudo-ECG

With a `[postprocess.ecg]` section, `beat post` also recovers the pseudo-ECG: the extracellular
potential at each electrode, in an infinite homogeneous conductor (`beat.ECGRecovery`), at every
saved time. It is computed in the same pass over `results.h5` as the activation map, so the ECG
adds no extra pass over the saved times. Without the section, `beat post` writes no ECG. The
electrodes are a table of name to position:

```toml
[postprocess.ecg]
unit = "cm"                     # the electrodes' length unit; default: geometry.unit
leads = "twelve-lead"           # or "none" (default): electrode potentials only
reference = "potential"         # or "position" (legacy simcardems), which needs twelve-lead
sigma_b = 1.0                   # bath conductivity (default 1.0)

[postprocess.ecg.electrodes]
LA = [4.0, -12.0, -7.0]
RA = [-15.0, 0.0, -10.0]
LL = [17.0, 11.0, 7.0]
V1 = [-3.0, 4.0, -9.0]
# ... V2 to V6
```

Instead of the inline table, the electrodes can come from a CSV `file` (a `name,x,y,z` header, or
no header with `names = [...]`, positions in `unit`, one of `m`, `cm` and `mm`) or, with neither, from
the geometry's own electrodes (`geometry.type = "file"` or `"folder"`, a cardiac-geometriesx
geometry). Give at most one of the table and the file. A config with neither is refused when it is
loaded unless its geometry is a file or a folder, and by `beat post` when that geometry has no
electrodes either. On a 2-D mesh the inline table gives 2-D positions, while a file and the geometry
give 3-D ones whose `z` must be 0 (it is dropped). `conductivity = "monodomain"` (the default)
recovers with the run's monodomain conductivity tensor (the calibrated one, with
`ep.conductivity.calibrate`), and `"identity"` with the unit tensor and `C_m = 1`, a scaled
potential. The electrodes' unit defaults to the mesh unit; for a `file` that unit, given or by
default, must be `m`, `cm` or `mm` (set `unit` when the mesh unit is another). The geometry's own
electrodes are in its unit, and `unit` does not apply to them.

- `ecg.csv` has `time`, then one column per electrode, in the order given: the electrodes you
  give, and nothing else.
- `leads = "twelve-lead"` also writes `ecg_leads.csv` (`time`, then `I, II, III, aVR, aVL, aVF,
  V1, ..., V6`) and `ecg_leads.png`. It needs the electrodes `LA`, `RA`, `LL` and `V1` to `V6`.
  Any others (`RL`, or a body-surface set) are written to `ecg.csv` and otherwise unused. The lead
  `V1` and the electrode `V1` are in separate files, so they never share a column. With
  `leads = "none"`, `beat post` deletes an earlier run's `ecg_leads.*`; without the section it
  touches no `ecg*` file.
- `reference` sets how a negative pole of more than one electrode is formed. I, II and III are the
  same under both.
  - `"potential"` (the default; Einthoven, Goldberger, Wilson): the mean of its electrodes'
    potentials, e.g. `aVR = φ(RA) - (φ(LA) + φ(LL))/2`, and, against Wilson's central terminal,
    `V1 = φ(V1) - (φ(LA) + φ(RA) + φ(LL))/3`.
  - `"position"` (legacy simcardems): the potential at the mean of its electrodes' *positions*,
    e.g. `aVR = φ(RA) - φ(LA_LL_mid)` and `V1 = φ(V1) - φ(WCT_pt)`. These derived points are not
    electrodes and are not written to `ecg.csv`; an electrode may not share their names.
- The positions are converted from `unit` to `geometry.unit`, and each must have as many
  coordinates as the mesh has dimensions.
- An electrode may lie inside the mesh, but the value there is a near-field one, not a
  body-surface potential, and `beat post` logs a warning naming it.
- `beat post` checks the section once it has built the geometry, before it reads any saved time,
  and refuses (exit 1) a position of the wrong length or a lead set missing an electrode, naming
  them.

A header-less electrode CSV of the legacy simcardems / Alya kind (one `x,y,z` row per electrode,
in the order LA, RA, LL, RL, V1 to V6) is converted to this table once, with the script
`scripts/electrodes_to_toml.py` in the repository (<https://github.com/finsberg/fenicsx-beat>).
It is not installed by pip: run it from a clone or a downloaded copy. It needs only numpy.
`--names A,B,...` gives another order, and `-o FILE` writes to a file instead of stdout. Append
its output to the config:

```bash
python scripts/electrodes_to_toml.py electrodes.csv --unit cm > ecg.toml
```

`[postprocess]` is outside the physics hash, so a finished run can be post-processed again with
other electrodes or leads. Such a rerun also redoes the activation map and the previews, and the
VTX conversion unless it is switched off:

```bash
beat post config.toml --set 'postprocess.ecg.electrodes.V1=[-3.5, 4.0, -9.0]' --set postprocess.vtx=false
beat post config.toml --set 'postprocess.ecg.reference="position"' --set postprocess.vtx=false
```

### `--overwrite` and `--restart`

Re-running into a non-empty output folder (e.g. an array-job index collision, or simply rerunning
by hand) is refused by default -- `beat` never silently deletes anything:

- `--overwrite` deletes *only the artifacts `beat` itself wrote* (everything listed above, plus
  `post/`, except the content-hashed `cell_model_<hash>.py`/`init_states/`/`calibration/` caches, which stay valid
  and are reused) and starts fresh. It does so only *after* the new config has been fully
  validated (the simulation is built first), so a mistake in the config never costs the previous
  results. Anything else in that folder -- notably your own `config.toml`/`.ode` files, if the
  output folder happens to be the config's own directory -- is left untouched.
- `--restart` continues from `restart.json`/`restart.h5` instead. It refuses if the run's
  **physics** has changed since the checkpoint was written: the check is a hash of the whole
  resolved config *excluding* the run length `solver.end_time`/`solver.num_beats`/`solver.BCL` (so
  extending the simulated time, or switching from `end_time` to `num_beats`/`BCL`, is fine;
  `BCL` only sets the run length, `num_beats x BCL` -- it doesn't pace anything, use a stimulus
  `period` for that, and `beat run` warns if no stimulus has one) and excluding `[output]` and
  `[postprocess]` entirely (change `save_every`, `checkpoint_every`, `performance`, any
  `[postprocess]` setting, freely across a restart). `geometry.folder` only matters for
  `geometry.type = "folder"` (where it *is* the mesh being simulated); for every generated
  geometry type it's just a cache location and is excluded like any other non-physics path.
  Restarting on a **different number of MPI ranks** than the original run is allowed. If the run
  stopped before its first checkpoint there is no `restart.json` yet, and both `--restart` and a
  plain rerun are refused with a message saying so -- use `--overwrite` to start over.
- A restart never rewrites a `results.h5` timestamp that's already there: io4dolfinx's h5py
  backend refuses a second write at a stored timestamp, so the runner skips it. Likewise, a
  checkpoint skips the functions `restart.h5` already holds at its time, which a run killed
  partway through writing that checkpoint leaves behind.
- A restart writes `results.h5` and `restart.h5` under a **mesh group of its own**: the first run
  writes io4dolfinx's default group `mesh`, the k-th restart `mesh-<k>`, and `restart.json` names
  the group holding its checkpoint. io4dolfinx stores a function's dofmap once per group and the
  values of every write in the writer's own numbering of the mesh, and a restart builds the mesh
  again -- partitioned and numbered differently on another number of ranks, and often on the
  same number too. Appended to the first run's group, its values would be read back scrambled,
  without an error. When the run **finishes**, `beat run` gathers every group of both files into
  `mesh` (writing `results.merging.h5`/`restart.merging.h5` and then replacing the originals; the
  values are only renumbered), so a finished run's files look like those of a run that was never
  restarted. A run killed before it finishes -- by a wall time, say -- keeps several groups
  until a later `--restart` finishes. `beat post` reads every group, as does
  `beat.cli.runner.result_steps(folder, comm)`, which lists every saved time with the group
  holding it; read `results.h5` yourself with `io4dolfinx.read_function(..., mesh_name=...)`
  if it has more than one.

## Units

Every physical quantity in the config is a pint string, `"<value> <unit>"` (e.g. `dt = "0.05 ms"`,
`sigma_el = "0.62 S/m"`) -- a bare number is rejected with a validation error naming the field.
The one field that needs a moment's thought is `stimulus.amplitude`: it's a *current density*, but
which dimension depends on the **stimulus type and, for a marker, the marker's own dimension** --
not the mesh's topological dimension. Precisely (`src/beat/cli/stimulus.py::_scaled_amplitude`,
mirroring `beat.stimulation.compute_effective_dim`):
`effective_dim = entity_dim + (3 - mesh.topology.dim)`, where `entity_dim` is the dimension of the
marked entity (facet or cell) for a `marker` stimulus, and the mesh's own topological dimension for
`box`/`random_endocardial`. A facet's `entity_dim` is always `mesh.topology.dim - 1`, so it always
cancels out to `effective_dim = 2` regardless of the mesh dimension; a cell marker's `entity_dim`
equals `mesh.topology.dim`, always cancelling to `effective_dim = 3`. In short:

- A `marker` stimulus on a **facet** marker is always areal, `uA/cm**2`, whatever the mesh's own
  dimension (1D, 2D or 3D).
- A `marker` stimulus on a **cell** marker, a `box` stimulus, and a `random_endocardial` stimulus
  are all always volumetric, `uA/cm**3`, likewise regardless of the mesh's own dimension.

A current per length (`uA/cm`) is therefore never valid. Get the dimension wrong and the config is
rejected before any solve, naming the mismatch: at parse time (`beat validate-config`) for `uA/cm`
and for a `box`/`random_endocardial` amplitude that isn't per volume; once the mesh is loaded for
a `marker` stimulus, whose facet-or-cell dimension is a property of the mesh.

(templates)=
## Templates

Each template under `src/beat/cli/templates/<name>/` is a runnable `config.toml` (plus any
companion `.ode` file) reproducing one of the tissue-level demos as closely as the CLI schema
allows; `beat init --template NAME` copies it (and its companions) into place. Where a demo does
something the schema can't express yet, the template's header comment documents the deviation --
summarized here:

| Template | Demo | Known deviation |
|---|---|---|
| `slab` | [slab.py](../demos/slab.py) | Cable partitioned into endo/mid/epi celltypes by raw x-position needs a geometry file holding the partition (`[cell.layers] source = "field"`); homogeneous ToR-ORd region instead. |
| `niederer_benchmark` | [niederer_benchmark.py](../demos/niederer_benchmark.py) | Strang splitting with merged half-steps (the CLI default) and `rush_larsen_2` (second order in time); the demo uses plain Strang because it reads the activation times after every step. |
| `fitzhughnagumo` | [fitzhughnagumo.py](../demos/fitzhughnagumo.py) | Rescaled from a dimensionless unit square to 100x100 mm; conductivity from the `Niederer` preset rather than the demo's arbitrary scalar `M`. |
| `diffusion` | [diffusion.py](../demos/diffusion.py) | The demo has no ODE/cell model at all (pure diffusion); the CLI always couples an ODE step, so this template ships a trivial `passive.ode` (`dv/dt = 0`) instead. |
| `pvc` | [pvc.py](../demos/pvc.py) | The demo's per-DOF g_Kr/g_Ks heterogeneity (right half of the cable) has nothing to key `[cell.layers]` off on the generated `interval` geometry (a geometry file holding the field would); homogeneous cable instead (no PVC emerges, but pacing/cell model match). |
| `pace_train` | [pace_train.py](../demos/pace_train.py) | The demo switches its stimulus off at runtime (a parameter schedule, future work); this template uses a fixed PDE pulse train for the whole run instead. |
| `lv_endocardial` | [lv_endocardial.py](../demos/lv_endocardial.py) | -- |
| `ukb_atlas` | [ukb_atlas.py](../demos/ukb_atlas.py) | Needs network access on first run (atlas download, cached afterwards with the mesh in `geometry.folder/<hash>/`). |
| `irksome_model_gotranx` | [irksome_model_gotranx.py](../demos/irksome_model_gotranx.py) | Uses `RadauIIA`/`stages=1` rather than the demo's `BackwardEuler()` (not expressible via `tableau`/`stages`); PDE stimulus box instead of the demo's non-default initial condition; uniform conductivity preset instead of the demo's piecewise-constant one. |
| `external_operator_gotranx` | [external_operator_gotranx.py](../demos/external_operator_gotranx.py) | Conductivity built from `[ep]` (the `Niederer` preset) rather than the demo's raw scalar `M`. |

`examples/cli/README.md` in the repository points at the same templates for anyone browsing the
source tree directly rather than an installed package.

## See also

- [Configuration reference](cli_reference.md) -- every section/field, generated from the pydantic
  models, so it can't drift from the code.
- [Running on a cluster](cli_cluster.md) -- SLURM array jobs, wall-time/`--restart` patterns, and
  solver advice for large meshes.
