# Running on a cluster

The `beat` CLI is designed so one `config.toml` can drive an array-job parameter sweep, and a long
run can survive a wall-time kill and be continued (`--restart`), possibly on a different node
allocation. This page assumes SLURM but the same ideas (override flags, exit codes, restart) apply
to any scheduler.

(mesh-once-run-many)=
## Mesh once, run many

Generating a mesh (especially a realistic `lv_ellipsoid`/`biv_ellipsoid`/`ukb` geometry) can take
much longer than a short SLURM job's queue-wait budget wants, and every array-job task sharing
one `config.toml` would otherwise regenerate (or race to regenerate) it independently. Build it
once, on a login node or a short single-task job, before submitting the sweep:

```bash
beat validate-config config.toml   # parse-time checks only: no mesh, no MPI-collective work
beat geometry config.toml          # build/cache the mesh once
```

`beat geometry` is exactly the same step `beat run` would do lazily on first use, cached in
`geometry.folder/<hash>/`, a subfolder keyed by a hash of the `[geometry]` section -- so running it
up front is purely an optimization, not a separate code path; every array-job task's own `beat run`
reuses the cache rather than rebuilding it. A sweep over a *geometry* parameter (e.g.
`--set geometry.dx=...` per task) is safe too: each distinct geometry gets its own subfolder, so
tasks never overwrite or delete each other's mesh. Tasks that need the same, not yet cached mesh
may each generate it, but every job generates into a private temporary folder that is atomically
renamed into place; whichever finishes first wins, and the others reuse its mesh and discard their
own copy. Warming the cache with `beat geometry` first (once per distinct geometry) avoids that
duplicated work. It's also the cheapest way to surface a marker-name typo
(a source of `[activation]`, `cell.layers`) or a missing fiber field (`fibers = "from_geometry"`) ahead of the
timed sweep: those checks need the actual mesh, so they only run once `beat run` has built or
loaded the geometry (see {ref}`Exit codes <exit-codes>`) -- with the mesh already cached, that
happens within seconds rather than after a from-scratch mesh generation inside the job.

If the config uses `activation.method = "eikonal"` or a `durrer` source, its activation times are
computed once and kept in the output folder (see
{ref}`What beat activation prepares <beat-activation>`). Tasks with an output folder each compute them
each, and never get in each other's way, whatever the sweep changes.

If that takes long and the sweep changes neither the geometry nor the activation, share one file:
put the sources in {ref}`a file of their own <activation-file>`, and prepare the times once:

```bash
beat activation config.toml        # writes activation-<hash>.h5 beside the activation.toml it names
```

Every task then reads that file, and `beat run --no-prepare` makes a task fail at once, rather than
compute, if it is stale. In a sweep over the geometry or `activation.method` the recipe can still
be shared: each mesh or method gets a file of its own, with the hash in its name, so prepare each
once before the array job.

## A SLURM array job for a parameter sweep

`--output-folder` and `--set` let one base `config.toml` be varied per array-job task without
copying files:

```bash
#!/bin/bash
#SBATCH --job-name=beat-sweep
#SBATCH --array=0-9
#SBATCH --ntasks=64
#SBATCH --time=04:00:00

DT=(0.01 0.02 0.05 0.1 0.2 0.01 0.02 0.05 0.1 0.2)
srun beat run config.toml \
    --output-folder "runs/${SLURM_ARRAY_TASK_ID}" \
    --set "solver.dt=\"${DT[$SLURM_ARRAY_TASK_ID]} ms\"" \
    --overwrite
```

`--output-folder` resolves against the **current working directory** the job runs in (unlike every
path *inside* the config file, which resolves against the config file's own directory -- see
{ref}`Overrides <overrides>`), so `runs/${SLURM_ARRAY_TASK_ID}` above lands next to wherever the
job script itself runs from. `--overwrite` makes the task safe to resubmit: if that array index's
output folder already has results in it (e.g. a resubmit after a scheduler-level failure, or
resubmitting the whole array because task 3 failed), `beat` would otherwise refuse to touch it
rather than silently deleting a previous task's output from under a differently-indexed rerun.

## Surviving a wall-time kill: `--restart`

For a run whose simulated time exceeds what a single job's wall-time allows, set a checkpoint
interval and let the job resubmit itself onto the same output folder:

```bash
#!/bin/bash
#SBATCH --job-name=beat-longrun
#SBATCH --time=24:00:00
#SBATCH --ntasks=64

# output.checkpoint_every = "50 ms" in config.toml
if [ -f output/restart.json ]; then FLAG=--restart; else FLAG=--overwrite; fi
srun beat run config.toml $FLAG
```

Resubmit the same script (e.g. from a scheduler dependency chain, `sbatch --dependency=afterany`,
or cron) until `run.json: status == "finished"`. Each resubmission picks up `--restart`
automatically once `output/restart.json` exists (written after the first successful checkpoint).
Before that -- the first submission, or a job killed before its first checkpoint, which leaves a
`results.h5` but no `restart.json` -- there is nothing to continue from, so the script starts over
with `--overwrite` (without it, `beat` refuses to touch the existing `results.h5`, saying that no
restart checkpoint exists yet). `--overwrite` is safe here: it only deletes `beat`'s own
artifacts, and only after the config has been validated.

Each resubmission writes `results.h5`/`restart.h5` under a mesh group of its own (its rebuild of
the mesh may be partitioned differently), and the job that finishes merges them all into one
group, rewriting both files once: budget the time and the temporary disk space (the size of the
two files) for that in the last job. Until then, read the results with `beat post` or through
`beat.cli.runner.result_steps` (see [`--overwrite` and `--restart`](cli.md)).

**What may change across a restart, and what may not:** `beat` refuses `--restart` if the run's
*physics* has changed since the last checkpoint, comparing a hash of the whole resolved config
except the run length (`solver.end_time`/`solver.num_beats`/`solver.BCL`) and everything under
`[output]`/`[postprocess]`. So between restarts you may freely:

- Extend `solver.end_time` or `solver.num_beats`, or switch between `end_time` and
  `num_beats`/`BCL`, to run longer than originally configured. (`BCL` only sets the run length,
  `num_beats x BCL`; it doesn't pace anything -- pacing comes from `activation.period`.)
- Change anything under `[output]` (`save_every`, `checkpoint_every`, `performance`, `log_every`,
  `fields`) or `[postprocess]`.
- Run on a **different number of MPI ranks** than the original job used (the checkpoint is read
  and redistributed across however many ranks the new job has).

But not, without `beat` refusing with an error naming the mismatch:

- `solver.dt`, `solver.splitting`, `solver.pde`/`solver.ode` settings, `[ep]`, `[cell]` (including
  `cell.ode_file`'s *contents*, not just its path -- editing the `.ode` file itself also counts as
  a physics change), `[activation]` (including what the file of `activation.file` says), or `[geometry]` (except `geometry.folder` for a *generated*
  geometry type, which is just a cache location there, not the physics itself -- it does count for
  `geometry.type = "folder"`, where it's the actual mesh being simulated).

## Exit codes for job-script branching

`0` success, `1` a configuration error (`ConfigError`, a command-line usage error, or a missing
`cli` extra), `2` a runtime failure (a blown-up, non-finite transmembrane potential, or any other
unexpected error, e.g. from mesh generation or I/O). A parse-time mistake (bad TOML, wrong units, an
unknown key) is always caught before any mesh is built or loaded; a marker-name or
fiber-availability mistake (which needs the actual mesh to check) or an unknown `cell.parameters`
name is caught right after that -- still well before the collective solve loop, but only cheap in wall-time
if the geometry was already built/cached ahead of time (see [Mesh once, run
many](#mesh-once-run-many)). Either way, a job script can branch on the exit code directly:

```bash
srun beat run config.toml $FLAG
case $? in
  0) echo "done" ;;
  1) echo "config or usage error, not retrying" >&2; exit 1 ;;
  2) echo "runtime failure (solver, I/O, mesh generation): check output/run.json and the log" >&2; exit 1 ;;
esac
```

`output/run.json` (`status: "running"|"finished"|"failed"`, plus `n_ranks`, wall-clock start/end,
and -- on a failure -- the error) is the same information in a form a later step or a monitoring
script can read back out of the output folder itself. It is only written once the run has started:
a failure while setting up the simulation (config, cell model, mesh, markers) leaves the output
folder untouched, so check the exit code and the job's own log for those.

## Env var overrides with scheduler-provided variables

`BEAT_<SECTION>__<KEY>` env vars (matched case-insensitively against the schema, e.g.
`BEAT_SOLVER__DT`) sit below `--set` and above the TOML file in precedence -- convenient for
piping a scheduler's own environment straight through without constructing a `--set` string in the
job script:

```bash
export BEAT_OUTPUT__FOLDER="runs/${SLURM_ARRAY_TASK_ID}"
export BEAT_SOLVER__DT="${DT_MS} ms"
srun beat run config.toml
```

(Note `BEAT_OUTPUT__FOLDER` here still resolves against the config file's directory like any other
in-file path, since it's not the dedicated `--output-folder` flag -- use that flag instead if you
need current-working-directory-relative resolution, as in the array-job example above.)

## Solver advice for large meshes

The default `solver.pde.linear_solver = "iterative"` (beat 0.17 and later) solves the PDE system by
preconditioned conjugate gradients (`ksp_type = "cg"`, `pc_type = "hypre"`,
`pc_hypre_type = "boomeramg"`), with `ksp_rtol` 1e-8 and the previous step's potential as the
initial guess (`ksp_initial_guess_nonzero = true`). Algebraic multigrid scales much better across
MPI ranks and mesh sizes than a direct factorization: on a biventricular EP mesh of 207 657
vertices a step took five CG iterations with the warm start and was faster than LU (43 against
52 ms), and on one of 28 629 vertices its activation times were within 2.7e-4 ms of LU's. PETSc's default `ksp_rtol`, 1e-5, is too loose for activation times; fine-tune
further with `--petsc-options`/`solver.petsc_options` if a particular mesh needs it.

On a small mesh, where a factorization is cheap, or to compare with a direct solve, set

```toml
[solver.pde]
linear_solver = "direct"
```

which uses an LU factorization (MUMPS), the default of beat <= 0.16, whose memory and time cost
grows faster than linearly with problem size. It is also the way to run on a PETSc built without
hypre, which beat refuses for `"iterative"`. The Irksome PDE (`solver.pde.type = "irksome"`) keeps
`"direct"`: a multi-stage tableau gives a non-symmetric system.
