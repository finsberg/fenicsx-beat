# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

`fenicsx-beat` (`beat` package) — cardiac electrophysiology simulator on FEniCSx/`dolfinx`. Solves the
Monodomain model (reaction-diffusion PDE + cell-model ODEs) via operator splitting. Requires a working
`dolfinx` install (container/conda); not pip-installable standalone. No Makefile — use `pip`/`pytest`/
`pre-commit` directly.

## Commands

```bash
pip install -e ".[test]"                                    # editable install + test deps (incl. pyvista, so the screenshot tests run)
pytest -v                                                    # full suite
pytest tests/test_monodomain.py::test_name -v                # single test
pytest --cov=beat --cov-report=html --cov-report=term -v     # with coverage (as CI does)
mpirun -n 2 pytest -v -m "not skip_in_parallel"               # MPI subset (as main-mpi.yml does)
pre-commit run --all-files                                   # ruff, ruff-format, mypy, cspell, etc.
```

- Tests that can't run under multi-rank MPI: mark `@pytest.mark.skip_in_parallel` (see
  `tests/test_monodomain.py`).
- CI dolfinx matrix: `stable` + `nightly` in `main.yml`, `stable` only in `main-mpi.yml`.

### `irksome` extra — install gotcha

`.[irksome]` (pulled by `.[test]`/`.[docs]`) installs `irksome[dolfinx]` from PyPI, but **that release
is broken**: it ignores `backend="dolfinx"` and imports `firedrake` anyway. Fix (what CI does, after
`pip install .[test]`):
```bash
pip install "irksome[dolfinx] @ git+https://github.com/firedrakeproject/Irksome.git"
```
Skipping this doesn't fail loudly — `tests/test_irksome_*.py` use `pytest.importorskip("irksome")`, so
they just silently skip.

## Architecture

Operator-split PDE/ODE solve per timestep:

- **PDE** (`base_model.py`, `monodomain_model.py`): `BaseModel` assembles a
  `dolfinx.fem.petsc.LinearProblem` from `variational_forms(dt)` (theta-scheme). `MonodomainModel`
  implements `Cm*dv/dt - div(M*grad(v)) - I_stim = 0` with conductivity `M` and a `Stimulus`
  (`stimulation.py`).
- **ODE** (`odesolver.py`): `ODESystemSolver` steps a cell-model RHS (`fun(states, t, parameters, dt)`,
  usually `gotranx`-generated from `odes/*.ode`/CellML). `BaseDolfinODESolver` /
  `DolfinODESolver` / `DolfinMultiODESolver` (per-region) bridge the numpy state array to/from dolfinx
  `Function`s via `local_project`. A backend implements `step` plus `_get_state`/`_set_state` (single region,
  `BaseDolfinODESolver`) or `_get_region_state`/`_set_region_state` (`BaseDolfinMultiODESolver`); the
  base classes do all state movement.
- **Coupling** (`monodomain_solver.py`): `SplittingSolver(pde, ode)` (`MonodomainSplittingSolver` is a
  deprecated alias that warns) drives Strang (default) or Godunov splitting (`splitting="strang"|"godunov"`;
  `theta=` is a deprecated alias): ODE step → project to PDE → PDE step → project back → second ODE
  half-step for Strang. Strang is only second order with PDE `theta=0.5` and a second-order gotranx
  scheme (`*_rush_larsen_2`). With `merge_half_steps=True` (Strang only; default `False` in Python, resolved to true for Strang in the CLI) consecutive ODE half-steps
  are merged (Godunov's cost, still second order); the state is then only valid after
  `synchronize()`, which `solve`, `restart_functions` and the CLI runner (before saves/checkpoints)
  call.
- **Irksome backend** (`irksome_model.py`, `irksome_odesolver.py`, `irksome` extra):
  `IrksomeMonodomainModel` / `IrksomeODESolver` / `IrksomeMultiODESolver` are drop-in alternatives that
  advance the PDE/ODE step with a fully implicit Runge–Kutta Butcher tableau instead of theta-rule/
  explicit; freely mixable with the default classes in `SplittingSolver`. `IrksomeMonodomainModel` goes through `BaseModel.__init__`
  (overrides `_setup_solver`/`_assemble_matrix`), so restart (to round-off), `monitor` and `bcs`
  (built with `irksome.backends.dolfinx.dirichletbc`) work. See install
  gotcha above.
- **external-operator ODE backend** (`external_operator_odesolver.py`, `external_operator` extra):
  `ExternalOperatorODESolver` / `ExternalOperatorMultiODESolver` are drop-in alternatives to
  `DolfinODESolver`/`DolfinMultiODESolver` built on `dolfinx-external-operator`'s
  `FEMExternalOperator`. Same scheme/order as today (still calls `fun(states, t, parameters, dt)` by
  keyword, unchanged) — only *how* it's evaluated/wired changes, not the numerics. Needs dolfinx
  < 0.12: until upstream supports 0.12, CI and the `docs` extra leave it out, its tests skip
  (`importorskip`) and `_config.yml` excludes its two demos from execution.
- **C backend** (`c_backend.py`, `c_backend_driver.c`): `compile_scheme`/`from_ode` compile
  gotranx-generated per-cell C plus a point-loop driver (rank 0 compiles into a hash-keyed cache,
  `$BEAT_C_CACHE` or `~/.cache/beat/c_backend`, all ranks load via ctypes) into a drop-in
  `fun(states, t, parameters, dt)` for `DolfinODESolver` (default scheme `rush_larsen_2`); optional OpenMP. A scheme with missing variables
  (`num_missing_variables`) is called with `missing_variables=...`, as `DolfinODESolver` does. Needs a C compiler at
  runtime (dolfinx already requires one). Demo: `demos/c_backend.py`.
- **Eikonal / reaction-eikonal** (`eikonal.py`, `eikonal_kernel.c`, `reaction_eikonal.py`,
  `activation.py`): `solve_eikonal`/`EikonalSolver` (Fast Iterative Method, C kernel built via
  `c_backend.build_library`, optional OpenMP, distributed by ghost min-exchange; any cell type,
  vertices only → P1). `FootCurrentODESolver` wraps any ODE solver with the Neic 2017 foot current
  (openCARP window, not the paper's Eq. 27); R-E+ = `SplittingSolver(pde, wrapped)`,
  R-E− = `SplittingSolver(None, wrapped)` (no PDE). `ActivationTracker` records max-dv/dt or threshold times.
  Wedge benchmark: `geometry.get_3D_wedge_geometry`, `scripts/reaction_eikonal_*.py`. Bath loading
  / pseudo-bidomain (`pseudo_bidomain.py`): `interface_layer` + `define_augmented_conductivity_tensor`
  (Neic Eqs. 14–15) for the monodomain, `VolumeConductor` (tissue+bath elliptic $\phi_e$ on a separate
  mesh, non-matching interpolation of `v`) and `LeadFieldElectrodes` (electrograms by reciprocity);
  wedge-in-bath geometry `get_3D_wedge_bath_geometry`; Fig. 7 pipeline
  `scripts/reaction_eikonal_wedge_leadfield.py` → `scripts/reaction_eikonal_wedge.py` →
  `scripts/reaction_eikonal_wedge_phie.py`, exchanging fields as grid arrays
  (`scripts/reaction_eikonal_wedge_grid.py`; bath margin 1 mm because 2 mm does not fit in memory at
  100 µm on the ~32 GB, ~21 GB free, machine).
- **Conductivities/units** (`conductivities.py`, `units.py`): `pint` quantities → `M` via
  `define_conductivity_tensor`; `default_conductivities` has literature sets ("Niederer", "Bishop", "Neic2017_wedge", "Neic2017_wedge_bath" with the bath `g_b`).
- **Geometry** (`geometry.py`): `Geometry` NamedTuple + 2D/3D slab helpers; real ventricular geometries
  come from `cardiac-geometriesx`/`ukb-atlas`/`fenicsx-ldrb` (`demos`/`docs` extras).
- **ECG** (`ecg.py`): `ECGRecovery`; `ElectrodePotentials` (one solve, potentials at named electrodes);
  `LeadSystem`/`twelve_lead` (leads from electrode potentials, `reference="potential"|"position"`);
  R-peak/T-wave interval detection. `scripts/electrodes_to_toml.py` converts an Alya-order electrode CSV
  into the `[postprocess.ecg.electrodes]` table.
- **Single-cell** (`single_cell.py`): standalone ODE-only cell-model solving (numba-jitted if
  available), for pacing protocols independent of tissue PDEs.
- **Telemetry** (`telemetry.py`): `BaseMonitor`/`NullMonitor`/`PerformanceMonitor`, threaded through
  `step()` via `monitor.track_time(...)`.
- **CLI** (`cli/`, entry point `beat`, `cli` extra): TOML-config-driven `init --template`/
  `validate-config`/`geometry`/`activation`/`run`/`post`/`version` (`config.py` pydantic models,
  `overrides.py` TOML < `BEAT_*` env < `--set` < flags, `runner.py`, `templates/`). `[activation]`
  has its sources (`[[activation.source]]`, `[activation.eikonal]`) or names a recipe with them
  (`file`; `sources.py` reads either into a `Recipe`; no dolfinx there, as in `config.py`), and a
  `method`: `stimulus` (`stimulus.py`, PDE stimuli), `eikonal` (foot
  current, `solvers.with_foot`) or `prescribed` (the cells' own stimulus per node, no sources).
  `activation.py` finds each source's cells and computes the times that `eikonal` and `durrer`
  sources need into `<output>/activation/<hash>.h5`, or `<recipe stem>-<hash>.h5` beside a recipe (`beat
  activation`; `beat run` when stale, never with `--no-prepare` or `--restart`). `restart.json` holds
  the hash of the times. Raise `PREPARED_FORMAT` there when the way those times
  are computed changes. Docs:
  `docs/cli.md`, `docs/cli_cluster.md`, `docs/cli_reference.md` (regenerate with
  `python scripts/gen_cli_reference.py` after changing `cli/config.py` or `cli/sources.py`). `overrides.py`, `log.py`,
  `_on_rank0`, the output-folder handling, the geometry cache and the io4dolfinx mesh-group helpers
  (`mesh_name`/`mesh_names`/`result_steps`/`merge_meshes`: each build of the mesh writes its own
  group, merged when a run finishes) are **copied into fenicsx-pulse's `pulse.cli`** with identical names — keep them in sync until they are extracted into a shared
  package (to be decided when simcardemsx gets its CLI).

Dolfinx API compat: `base_model.py`/`odesolver.py`/`utils.py`/`ecg.py` branch on
`packaging.version.Version(dolfinx.__version__)` — check for an existing `_dolfinx_version >=
Version(...)` branch before assuming one API shape.

## Demos and docs

- `demos/*.py` are jupytext "light format" scripts (`# # Title` / `# ...` → markdown cells, `# +`/`# -`
  bracket code cells) executed directly as notebooks by Jupyter Book. **Do not** wrap demo logic in
  `def main(): ...` / `if __name__ == "__main__"` — it silently never runs when built into the docs.
- `docs/math_background.md` is the canonical notation reference ($v$, $M$, $\chi$, $C_m$, $I_{ion}$,
  $I_{stim}$, $\theta$, matching `beat` API arg names) — keep new demos/docs consistent with it rather
  than inventing new symbols.
- `docs/architecture.md` ("Code structure") lists every public class by role;
  `tests/test_architecture_docs.py` fails if a public class is missing there or a module is missing from
  `docs/api.rst`, so update both when adding one.
- Inline code that names a documented `beat` object (`SplittingSolver`, `Class.method`,
  `beat.module.func`) is linked to `docs/api.rst` automatically by `docs/_ext/autolink_literals.py`;
  write plain backticks, not `{py:class}` roles. Bare member names (`v`, `step`) and ambiguous names
  stay plain. Diagrams are ```` ```{mermaid} ```` blocks (`sphinxcontrib-mermaid`).
- `demos/index.md` is a flat, grouped index of every demo. When adding a demo, add it to both this and
  `_toc.yml`.
- `odes/` holds third-party CellML/`.ode` cell-model sources (not part of the `beat` package).
- `plugins/fenicsx-beat/` is a Claude Code plugin (marketplace manifest in `.claude-plugin/`) with the
  `beat-simulation` skill. When adding/removing a demo, CLI template, public class or CLI config key,
  update the skill's files; `tests/test_claude_plugin.py` fails on stale names and on a `plugin.json`
  version that differs from `pyproject.toml` (bump-my-version updates both).
