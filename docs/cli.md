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

`beat init --template NAME` copies `NAME`'s `config.toml` (and its companion files, e.g. the `.ode`
model) from the package's built-in templates -- see the [templates
table](#templates) for the full list, one per row. Without `--template`, it defaults to `slab`, a
thin box of tissue stimulated at one end (the simplest possible geometry, good for checking the CLI
wiring itself) with `geometry.type = "box_slab"` -- a structured tetrahedral box built directly by
`beat` in memory on every run (cheap; nothing is written to disk), no `gmsh`/mesh-generation tool of
your own needed. `beat init --template lv_endocardial`/`ukb_atlas` instead generate a real gmsh mesh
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
description = "ToR-ORd cell type"         # optional, as is `unit`
```

A table needs at least one of `unit`, `values` and `description`. The `unit` of a field of
activation times is applied: `s` is converted to ms ([Fields of times](#activation-fields)). For any
other field it only says what the values are, and they are not converted. `description` changes
nothing and is not part of the physics hash, so editing it does not stop a restart. The file must be
written with `io4dolfinx.write_function(..., on_input_mesh=True)`: one written without it is read
back in the wrong order, with no error. A field with a `values` legend is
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

(activation)=
## Activation

`[activation]` says how the tissue is activated, and its sources, the `[[activation.source]]`
tables, where and when. `method` chooses between three ways:

| `method` | What activates the tissue | Reads |
|---|---|---|
| `"stimulus"` | a current in the PDE, from the sources | the sources, `amplitude`, `duration` |
| `"eikonal"` | a foot current in every cell, at the time an eikonal wave from the sources arrives (reaction-eikonal) | the sources, `[activation.eikonal]`, `[activation.foot]` |
| `"prescribed"` | the cell model's own stimulus, at the times of a field | `times`; no sources |

`start` (default 0 ms) is when the first beat starts, and `period`, if given, starts another beat
every period until the end of the run. A time before t = 0, where the run starts, would miss its
beat and is refused with every method: `start` plus the source's `time`, and for a wave, a random
point or a field the time of each node, point or cell. Raise `start` then, for example when a field
holds times relative to the QRS complex. The keys of the other methods may stay in the file: they are
ignored, so `method` alone switches between them. Without `[activation]` only the cell model's own
stimulus, if it has one, activates the tissue, as in the `pvc` template.

### A stimulus in the PDE

A slab stimulated in one corner:

```toml
[activation]
method = "stimulus"
amplitude = "50000 uA/cm**3"      # a box is a volume, so per volume
duration = "2 ms"                 # the default

[[activation.source]]
type = "box"
min = [0.0, 0.0, 0.0]             # in the mesh's unit, here m
max = [0.0015, 0.0015, 0.0015]

[activation.eikonal]              # read only by method = "eikonal"
velocity = { fibre = "0.5728 mm/ms", sheet = "0.2104 mm/ms", normal = "0.2104 mm/ms" }
latency = "1.5146 ms"
```

Each source has a `time` of its own (default 0 ms), counted from the start of each beat. It may be
negative if `start` makes up for it: times before t = 0 are refused. S1-S2
pacing is therefore one source per stimulus, without a `period`:

```toml
[[activation.source]]             # S1: the left edge
type = "box"
min = [0.0, 0.0]
max = [1.0, 50.0]

[[activation.source]]             # S2: a quarter of the sheet
type = "box"
min = [0.0, 0.0]
max = [25.0, 25.0]
time = "310 ms"
```

A finite train of pulses is written in the same way.

`--set` reaches the sources by their place in the config, counted from 0:

```bash
beat run config.toml --set 'activation.source.1.time="290 ms"'
```

(activation-sources)=
### The sources

| `type` | What it selects | Its keys |
|---|---|---|
| `box` | the cells wholly inside | `min`, `max` |
| `point` | the cells whose midpoint is within `radius` of `point`, and always the nearest cell | `point`, `radius` (a length such as `"0.5 mm"`; default 0, one cell) |
| `marker` | the facets or the cells with a marker of the geometry | `marker` |
| `random_endocardial` | random points on the endocardium, each with a random delay (a crude Purkinje network) | `markers`, `num_points`, `delay_range`, `seed`, `tol` |
| `durrer` | the endocardium of both ventricles, in the order a wave from Durrer's early sites reaches it | `anterior` (required), `velocity`, `max_height`, `cells` |
| `field` | the whole tissue, each point at the time a field gives | `field` |

Every source also takes `time`. Coordinates are in the mesh's unit, and a box or a point that
misses the mesh is refused with the mesh's unit and extent. The defaults are in the
[reference](cli_reference.md).

- `random_endocardial` picks other points on another number of MPI ranks, for the same `seed`. Under
  `"eikonal"` the points are those of the run that [prepared the times](#beat-activation), on whatever
  number of ranks that was, and a later run on another number keeps them. The cells of a point are
  those whose midpoint is within `tol` of it along every axis. `tol` is a number in the mesh's unit
  (default 1.0), so on a mesh in metres it must be set, or every point activates the whole heart
  (`beat` warns then).
- `durrer` needs a 3-D mesh of both ventricles with facet markers for the two endocardial surfaces
  (`LV_ENDO` and `RV_ENDO`, or the older `LV` and `RV`), the epicardium (`EPI`) and the base
  (`BASE`, or the valve planes `MV`, `AV`, `TV` and `PV`).
  `anterior` is what lies in front of the heart, such as the pulmonary valve: a cell marker,
  `{ region = "PULMONARY_VALVE" }`, whose centroid is used, or a point, `{ point = [x, y, z] }`.
- With `cells = "myocardium"` (the default), a facet that belongs to no cell of the myocardium, only
  to a valve plug or a bath, gets no `durrer` time. `cells = "all"` starts from those facets too.
- `field` names a scalar P1 field of times ([below](#activation-fields)). Under `"stimulus"`, a cell
  with a node that has no finite time is not stimulated, and the log gives the number of such
  cells.

(activation-amplitude)=
### The amplitude

One `amplitude` serves every source. Its unit depends on what the sources stimulate:

| Stimulates | Sources | `amplitude` |
|---|---|---|
| a volume of tissue | `box`, `point`, `random_endocardial`, `marker` on cells | `uA/cm**3`, required |
| a surface of tissue | `marker` on facets | `uA/cm**2`, required |
| the membrane | `durrer`, `field` | `uA/cm**2`, by default 40; or `uA/cm**3`, which is divided by `ep.chi` |

The mesh's own dimension does not matter: a box on a 2-D mesh still takes `uA/cm**3`. A facet
marker's `uA/cm**2` (thousands, in the templates) and a `durrer` source's (40) are different
quantities, so a marker on facets cannot be combined with a source of another kind. A volume and a
membrane source can share an amplitude in `uA/cm**3`. Only `method = "stimulus"` uses the amplitude.

(reaction-eikonal)=
### Reaction-eikonal

The slab above becomes a reaction-eikonal run when `method` changes:

```toml
[activation]
method = "eikonal"
```

`beat` solves the eikonal equation from the sources with the velocities in `[activation.eikonal]`,
and starts the action potential of each node at the time the wave arrives, with a foot
current (`beat.reaction_eikonal.FootCurrentODESolver`). The PDE still runs, without a stimulus: this
is R-E$^+$. Without the PDE as well, it is R-E$^-$:

```toml
[solver.pde]
type = "none"
```

With `type = "none"` the cells are stepped on their own, without diffusion, and the conductivities
are used by the pseudo-ECG only. It goes with `"eikonal"`, `"prescribed"` or the cell model's own
stimulus. `method = "stimulus"` is refused, since its current is in the PDE.

- With fibres, `velocity` needs `fibre` and `sheet`. `normal` defaults to `sheet`, and may differ
  from it only if the geometry has sheets. With isotropic fibres, give `fibre` alone. On a 2-D mesh
  `sheet` is the velocity across the fibres, and there is no `normal`.
- The foot current acts only while `v` is below `activation.foot.V_th`. Its defaults are for a `v` in
  mV, so a normalized model needs both `V_th` and `A` set, such as
  `foot = { V_th = 0.5, A = 0.01 }` for Mitchell-Schaeffer, whose `v` goes from 0 to 1. A model that
  starts at or above `V_th` is refused.
- `latency` is added to every time of the eikonal solve, for the delay between a stimulus and the
  wave it starts.
- A `field` source gives the activation times themselves. It must then be the only source, needs no
  `[activation.eikonal]`, and must have a finite time at every node.
- The mesh must be 2-D or 3-D, so the cables (`geometry.type = "interval"`) of the `pvc` and
  `pace_train` templates cannot use `"eikonal"`.
- A point of a `random_endocardial` source keeps its own delay even if the wave from another point
  reaches it first. It can be late by at most the width of `delay_range`.

A beat of a whole heart, started from Durrer's sites and repeated every 800 ms:

```toml
[activation]
method = "eikonal"
start = "130 ms"
period = "800 ms"

[[activation.source]]
type = "durrer"
anterior = { region = "PULMONARY_VALVE" }     # a cell marker of the geometry
velocity = "2 mm/ms"                          # along the endocardium
max_height = 0.85                             # no source above it (0 = apex, 1 = base)

[activation.eikonal]                          # through the wall
velocity = { fibre = "1.106 mm/ms", sheet = "0.737 mm/ms", normal = "0.369 mm/ms" }
```

Durrer's sites can stimulate the PDE instead. The source needs no amplitude then, since `durrer` has
a default, and here `anterior` is a point:

```toml
[activation]
method = "stimulus"
period = "1000 ms"

[[activation.source]]
type = "durrer"
anterior = { point = [0.0384, -0.0403, 0.0223] }     # in the mesh's unit, here m
```

### Prescribed activation times

Measured or precomputed activation times can drive the cell model's own stimulus:

```toml
[activation]
method = "prescribed"
times = "lat"
period = "800 ms"                 # without it each node fires once

[fields.lat]
file = "lat.h5"
name = "lat"
element = "P_1"
unit = "ms"
```

There are no sources. `times` is a scalar P1 field, from a `[fields.<name>]` table or the geometry
file, with a finite time at every node.

- The cell model's stimulus must be on: a config with its amplitude at 0 is refused, naming the
  parameter.
- `beat` knows the stimulus parameters of ToR-ORd (`i_Stim_Start` and those beside it) and ten
  Tusscher (`stim_start`). For another model, name them in `start_parameter` and
  `period_parameter`. A `start_parameter` other than the one `beat` knows needs its
  `period_parameter` too, with a `period`: `beat` does not guess it.
- Times that would not fire are refused. `start` plus the time must not be negative. Ten Tusscher's
  stimulus is cut off at the end of each period, so with a `period`, `start` plus the time plus the
  stimulus duration must not exceed it. With either model, a `period` no longer than the stimulus
  is refused, because the stimulus would never go off.
- `solver.ode.type` must be `"dolfin"` (the numpy or the C step).

(activation-fields)=
### Fields of times

The `unit` of a field of times is applied: times in `s` are converted to ms. Without a unit they are
read as ms, and the log says so.

A file named in `[fields]` must be written with `on_input_mesh=True`. One written without it is read
back in the wrong order, **without an error**:

```python
from mpi4py import MPI

import cardiac_geometries
import dolfinx
import io4dolfinx

geo = cardiac_geometries.geometry.Geometry.from_file(MPI.COMM_WORLD, "heart.h5")
lat = dolfinx.fem.Function(dolfinx.fem.functionspace(geo.mesh, ("Lagrange", 1)), name="lat")
...  # fill lat.x.array
io4dolfinx.write_function("lat.h5", lat, name="lat", backend="h5py", on_input_mesh=True)
```

`geo.mesh` must come from the geometry the run uses.

### The cells' own stimulus

ToR-ORd and ten Tusscher have a stimulus of their own, which fires every cell at once and would hide
the activation. Switch it off for `"stimulus"` and `"eikonal"`, as the templates do:

```toml
[cell]
ode_file = "ToRORd_dynCl_endo.ode"
parameters = { i_Stim_Amplitude = 0.0 }       # stim_amplitude for ten Tusscher
```

`beat run` warns if it is on.

(beat-activation)=
### What `beat activation` prepares

Two kinds of activation need times that are computed from the mesh first: `method = "eikonal"` (but
for a `field` source), and a `durrer` source under `"stimulus"`. `beat activation config.toml`
computes them and stores them in the output folder, as `activation/<hash>.h5`. For any other config
it says that there is nothing to prepare. The hash is that of everything the times depend on: the
method and the geometry with its tags, and under `"eikonal"` the sources, the velocities and the
fibres, under `"stimulus"` the `durrer` sources. The runs of a sweep therefore keep a file each, and
`--overwrite` leaves them in place.

`beat run` does the same when the file is missing. A later run reuses the file, on any number of
ranks. `beat run --no-prepare` refuses a missing file, naming `beat activation`. Give both
commands the same `--output-folder`, if any.

`beat run --restart` computes nothing either, and continues only with the times the run started with.
It is refused if their file is missing, or if it was prepared again on another number of ranks: the
times then differ, if only by round-off. Put the original file back then, or prepare it again on the
number of ranks in `restart.json` (`activation_times`), or start the run again.

(activation-file)=
### Sources in a file of their own

Configs that share their sources can keep them in one file, a recipe, and name it:

```toml
[activation]
file = "activation.toml"          # relative to the config
method = "eikonal"
```

The recipe has the same tables, without the `activation.` in front:

```toml
# activation.toml
[[source]]
type = "box"
min = [0.0, 0.0, 0.0]
max = [0.0015, 0.0015, 0.0015]

[eikonal]
velocity = { fibre = "0.5728 mm/ms", sheet = "0.2104 mm/ms", normal = "0.2104 mm/ms" }
```

- A config has either `file` or sources of its own; both together are refused.
- `--set` and `BEAT_*` do not reach the recipe. Name another one instead:
  `--set 'activation.file="activation-fast.toml"'`.
- `config.resolved.toml` holds only the path of the recipe, so keep the recipe with the results.
- The prepared times are stored beside the recipe, under its name and a hash of what they depend
  on (the sources, the geometry, `activation.method`): `activation-<hash>.h5` for `activation.toml`.
  Configs that name the recipe and need the same times share that file; those with another mesh or
  method get a file of their own. Each change to the sources or the mesh writes a new file and
  leaves the old ones, which may be deleted unless a run still to be restarted used them. A file of
  that name that `beat` did not write is never overwritten.

(from-stimulus)=
### From `[[stimulus]]` to `[activation]`

Up to beat 0.17 the config listed `[[stimulus]]` tables. They are now refused. Before:

```text
[[stimulus]]
type = "marker"
marker = "ENDO"
amplitude = "2000 uA/cm**2"
duration = "1 ms"
start = "5 ms"
period = "800 ms"
```

After:

```toml
[activation]
method = "stimulus"
amplitude = "2000 uA/cm**2"
duration = "1 ms"
start = "5 ms"
period = "800 ms"

[[activation.source]]
type = "marker"
marker = "ENDO"
```

`amplitude`, `duration`, `start` and `period` are now the same for all sources; what differs between
them is each source's `time`. Old tables that differ in `amplitude`, `duration` or `period` have no
equivalent in one run. `num_pulses` is gone: write one source per pulse, each with its `time`,
and no `period`. A run that was started with `[[stimulus]]` can be neither restarted nor
post-processed with this version of `beat`. A run without a stimulus in the PDE, and without
`[activation]`, still can.

## Commands

`validate-config`, `geometry`, `activation`, `run` and `post` all take a config path and accept repeatable
`--set KEY=VALUE` overrides. `init` takes an optional config path (default `config.toml`) but no
`--set` (there's no existing config to override yet). `version` takes neither -- it only prints
version numbers. The global `-v/--verbose`, `--log-all-cpus` and `--dry-run` flags are accepted
by every subcommand, either before or after the subcommand name: `beat -v run config.toml` and
`beat run config.toml -v` are equivalent.

| Command | Behaviour |
|---|---|
| `beat init [config.toml] [--template NAME] [--force]` | Write a starter config from a template (default: `slab`); `--force` overwrites existing files. |
| `beat validate-config config.toml` | Parse + validate + print the resolved config, and check that its input files exist (`cell.ode_file`, a file geometry's `path` or `recipe`, `activation.file`, each `[fields.*]` `file`, `postprocess.ecg.file`). Also checks the sources of `[activation]`. Builds nothing (no mesh, no MPI-collective work). |
| `beat geometry config.toml` | Generate (or load) the geometry and stop. For a generated type the mesh is cached in `geometry.folder/<hash>/` and reused across the other commands and reruns. |
| `beat activation config.toml [--output-folder P]` | Compute the activation times that the config needs into the output folder (or beside `activation.file`), and stop; see [What `beat activation` prepares](#beat-activation). Builds the geometry first if needed. |
| `beat run config.toml [--restart] [--overwrite] [--no-prepare] [--output-folder P] [--petsc-options "..."]` | Run the simulation. It first builds a file geometry from its recipe and the activation times if they are missing or stale; `--no-prepare` refuses them instead. |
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

- Bad TOML, wrong units, an unknown TOML key or geometry/source/solver `type` (in the config
  or the file of `activation.file`), a missing `cell.ode_file` or an unknown `cell.scheme` -- all
  reported before any mesh is built or loaded.
- A `cell.parameters`/`cell.regions.*.parameters` name that the cell model doesn't have is reported
  when the cell model is generated, which is after the geometry has been built or loaded.
- Marker names (the sources of `[activation]`, `cell.layers`) and fiber availability (`fibers = "from_geometry"`
  needing an `f0` from the geometry) can only be checked once the mesh has actually been built or
  loaded, since they *are* properties of that mesh -- so these are reported early in `beat run`,
  right after the geometry step, but not before it.
- The other errors of `[activation]` that need the mesh or the cell model are not found earlier
  either: a box or a point that misses the mesh, an `amplitude` in the wrong unit for a marker, an
  `[activation.eikonal]` velocity that does not go with the fibres, nodes that no source reaches, a field
  without a finite time where one is needed, times before t = 0, a `foot.V_th` that the cell model
  starts at or above, and with `"prescribed"` a cell stimulus that is off or unknown. The last three
  come after the cell model is generated.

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
with the run the element size, the time step, `C_m`, `chi`, the cell model and its scheme. The
cells' own stimulus, if beat knows its parameters, is off there. The rest is beat's default, not the
run's: a 3-D slab of tetrahedra, Strang splitting with plain half-steps, the theta PDE at theta =
0.5 and a consistent mass matrix. A run that differs there (a lumped mass, Godunov splitting,
another theta or PDE type, a 1-D or 2-D mesh) gets a warning naming each difference, since its
velocities may then miss the targets.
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
   `BEAT_ep__c_m` both resolve to `ep.C_m` (whose field name is mixed-case). Names that you or the
   cell model chose (parameters, regions, fields, points, electrodes) must be written as they are:
   `BEAT_CELL__PARAMETERS__i_Stim_Amplitude`. The same goes for `--set`. Variables without
   `__`, such as `BEAT_C_CACHE` or `BEAT_OPENMP`, configure other parts of `beat` and are not
   config overrides; one that looks like a mistyped override (`BEAT_SOLVER_DT`) prints a warning.
3. `--set dotted.key=value` (repeatable). `value` is parsed as a TOML literal, the same way it
   would appear on the right-hand side of a `key = value` line in the file:
   - `--set 'solver.dt="0.02 ms"'` (a quantity is still a quoted string)
   - `--set ep.conductivity.sigma_il=0.2`
   - `--set 'postprocess.points.P1=[0,0,0]'`
   - List elements are addressed **by index**: `--set postprocess.points.P1.0=0.5` sets the first
     coordinate of the point `P1`.
   - The same goes for the sources: `--set 'activation.source.0.time="5 ms"'`. Those in
     [a file of their own](#activation-file) are out of reach.
   - Unknown keys are an error (`ConfigError`), never silently dropped.
4. Dedicated flags on `beat activation`/`beat run`/`beat post`: `--output-folder` and (on `beat run`)
   `--petsc-options`.

`--output-folder` overrides `output.folder` and, unlike every path *inside* the config file,
resolves against the **current working directory** rather than the config file's directory --
handy for array jobs launched from one shared directory (see
[Running on a cluster](cli_cluster.md)).

`--petsc-options "-ksp_type cg -pc_type hypre"` merges into `solver.petsc_options` (parsed with
`shlex`, each `-key value` pair; a bare `-flag` becomes `True`). Negative numbers are accepted as
option *values*, not mistaken for the next flag, e.g. `--petsc-options "-ksp_rtol -1e-6"`.

Relative paths written *inside* the config file (`cell.ode_file`, `geometry.folder` for `type =
"folder"`, `geometry.path` and `geometry.recipe` for `type = "file"`, `activation.file`, the `file`
of a `[fields.<name>]` table and of `[postprocess.ecg]`, `output.folder`) resolve against **the
config file's own directory**, not the current working directory -- so `beat run
/abs/path/to/config.toml` from anywhere still finds `ode_file`/the mesh next to the config, which
matters once a cluster job script `cd`s elsewhere before running `srun beat run ...`.

Whatever the config resolves to after all four layers, it's written out in full to
`output/config.resolved.toml` at the start of every `beat run` -- the single source of truth for
"what actually ran". Of a recipe named by `activation.file` it holds only the path, so keep that
file unchanged beside the results, or copy it.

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
  activation/<hash>.h5      # prepared activation times (only for method = "eikonal" or a durrer source, written in the config); kept by --overwrite
  results.h5               # io4dolfinx: v (+ output.fields), every output.save_every; the calibrated conductivities (S/m) as the attributes "conductivity", which `beat post` reads
  restart.h5                # io4dolfinx: v and every ODE state, every output.checkpoint_every and at the end
  restart.json              # {"ep": {t, step, mesh, physics_hash, activation_times, functions, state_names, solver}}: the latest complete checkpoint, the mesh group of restart.h5 holding it, and a hash of the run's physics (beat <= 0.7.2 wrote these keys at the top level, beat <= 0.17 no mesh; still read)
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
  `post/`, except the content-hashed `cell_model_<hash>.py`/`init_states/`/`calibration/`/`activation/`
  caches, which stay valid and are reused) and starts fresh. It does so only *after* the new config has been fully
  validated (the simulation is built first), so a mistake in the config never costs the previous
  results. Anything else in that folder -- notably your own `config.toml`/`.ode` files, if the
  output folder happens to be the config's own directory -- is left untouched.
- `--restart` continues from `restart.json`/`restart.h5` instead. It refuses if the run's
  **physics** has changed since the checkpoint was written: the check is a hash of the whole
  resolved config *excluding* the run length `solver.end_time`/`solver.num_beats`/`solver.BCL` (so
  extending the simulated time, or switching from `end_time` to `num_beats`/`BCL`, is fine;
  `BCL` only sets the run length, `num_beats x BCL` -- it doesn't pace anything, use
  `activation.period` for that, and `beat run` warns if `num_beats` is
  given without it) and excluding `[output]` and
  `[postprocess]` entirely (change `save_every`, `checkpoint_every`, `performance`, any
  `[postprocess]` setting, freely across a restart). `geometry.folder` only matters for
  `geometry.type = "folder"` (where it *is* the mesh being simulated); for every generated
  geometry type it's just a cache location and is excluded like any other non-physics path.
  Of `[activation]` the hash holds the keys its method reads and the sources, not where they are
  written: moving them between the config and a recipe is no change. A restart never computes
  activation times, and is refused if those it would use are
  [not the ones its run started with](#beat-activation).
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
Among the exceptions are the velocities, where a bare number is mm/ms, and the numbers in the mesh's
own unit: the sizes in `[geometry]`, and coordinates such as a box source's `min` and `max`.

The one key that needs a moment's thought is `activation.amplitude`. It is a current density, per
area or per volume depending on what the sources stimulate; the table is under
[The amplitude](#activation-amplitude). A current per length (`uA/cm`) is never valid. The wrong
dimension is refused before anything is solved: by `beat validate-config` for `uA/cm`, and for a
`box`, `point` or `random_endocardial` source with an amplitude that is not per volume; and once the
mesh is loaded for a `marker`, since only the mesh knows whether it is on facets or cells.

(templates)=
## Templates

Each template under `src/beat/cli/templates/<name>/` is a runnable `config.toml` (plus its `.ode`
model) reproducing one of the tissue-level demos as closely as the CLI schema allows;
`beat init --template NAME` copies both into place. Where a demo does something the schema can't express yet,
the template's header comment documents the deviation -- summarized here:

| Template | Demo | Known deviation |
|---|---|---|
| `slab` | [slab.py](../demos/slab.py) | Cable partitioned into endo/mid/epi celltypes by raw x-position needs a geometry file holding the partition (`[cell.layers] source = "field"`); homogeneous ToR-ORd region instead. |
| `niederer_benchmark` | [niederer_benchmark.py](../demos/niederer_benchmark.py) | Strang splitting with merged half-steps (the CLI default) and `rush_larsen_2` (second order in time); the demo uses plain Strang because it reads the activation times after every step. |
| `fitzhughnagumo` | [fitzhughnagumo.py](../demos/fitzhughnagumo.py) | Rescaled from a dimensionless unit square to 100x100 mm; conductivity from the `Niederer` preset rather than the demo's arbitrary scalar `M`. |
| `diffusion` | [diffusion.py](../demos/diffusion.py) | The demo has no ODE/cell model at all (pure diffusion); the CLI always couples an ODE step, so this template ships a trivial `passive.ode` (`dv/dt = 0`) instead. |
| `pvc` | [pvc.py](../demos/pvc.py) | The demo's per-DOF g_Kr/g_Ks heterogeneity (right half of the cable) has nothing to key `[cell.layers]` off on the generated `interval` geometry (a geometry file holding the field would); homogeneous cable instead (no PVC emerges, but pacing/cell model match). |
| `pace_train` | [pace_train.py](../demos/pace_train.py) | The demo switches its stimulus off at runtime (a parameter schedule, future work); this template repeats its PDE stimulus every `activation.period` for the whole run instead. |
| `lv_endocardial` | [lv_endocardial.py](../demos/lv_endocardial.py) | -- |
| `ukb_atlas` | [ukb_atlas.py](../demos/ukb_atlas.py) | Needs network access on first run (atlas download, cached afterwards with the mesh in `geometry.folder/<hash>/`). |
| `irksome_model_gotranx` | [irksome_model_gotranx.py](../demos/irksome_model_gotranx.py) | Uses `RadauIIA`/`stages=1` rather than the demo's `BackwardEuler()` (not expressible via `tableau`/`stages`); a box source instead of the demo's non-default initial condition; uniform conductivity preset instead of the demo's piecewise-constant one. |
| `external_operator_gotranx` | [external_operator_gotranx.py](../demos/external_operator_gotranx.py) | Conductivity built from `[ep]` (the `Niederer` preset) rather than the demo's raw scalar `M`. |

`examples/cli/README.md` in the repository points at the same templates for anyone browsing the
source tree directly rather than an installed package.

## See also

- [Configuration reference](cli_reference.md) -- every section/field, generated from the pydantic
  models, so it can't drift from the code.
- [Running on a cluster](cli_cluster.md) -- SLURM array jobs, wall-time/`--restart` patterns, and
  solver advice for large meshes.
