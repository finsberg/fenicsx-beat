"""Wire the builders together, run the splitting time loop, write results and restarts.

Output folder layout (``conf.output.folder``)::

    config.resolved.toml   the fully resolved configuration of the (latest) run
    run.json               run metadata (versions, ranks, physics hash, status:
                           running/finished/failed)
    results.h5             io4dolfinx: ``v`` (+ ``output.fields``) every ``output.save_every``
    restart.h5             io4dolfinx: ``v`` and every ODE state (``state_<name>``)
    restart.json           the latest checkpoint, under the key ``"ep"``: t, step, mesh (the
                           mesh group of restart.h5 holding it), physics hash, ...
    output.log             log file (``output_all_cpus.log`` too when running on >1 rank)
    performance.json       timing summary (only with ``output.performance = true``)

Both files are HDF5, written and read with io4dolfinx's h5py backend (:data:`IO_BACKEND`),
named in every call: io4dolfinx 2.0 changed its default from adios2 to h5py, and neither
reads the other's files.

Each build of the mesh writes under a mesh group of its own (see :func:`mesh_name`): a fresh run
under io4dolfinx's default, :data:`MESH`, the k-th restart under ``mesh-<k>``. io4dolfinx stores
a function's dofmap (and the mesh's cell permutations) once per mesh group, with its first write,
and the values of every write in the writer's own dof numbering. A restart builds the mesh
again, and that build can be partitioned and numbered differently (on another number of ranks
always, on the same number often), so its values appended under the first build's group would
be read back through the old dofmap: scrambled, without an error. Readers go through
:func:`result_steps`, and a restart reads the mesh group ``restart.json`` names. A run that
finishes gathers every group of both files into one, :data:`MESH` (:func:`merge_meshes`), so a
finished run's files look like those of a run that was never restarted.

The h5py backend refuses a function written at a timestamp it already holds. So a restarted run
never writes a result at a time ``<=`` the last one already saved, and a checkpoint skips the
functions its mesh group already holds at its time.
"""

import datetime
import json
import logging
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Callable

from mpi4py import MPI

import dolfinx
import h5py
import io4dolfinx
import numpy as np

from ..monodomain_solver import ODESolver, SplittingSolver
from ..telemetry import NullMonitor, PerformanceMonitor
from .activation import (
    PREPARED_FOLDER,
    activation_times,
    ensure_prepared,
    prescribed_parameters,
    warn_of_cell_stimulus,
)
from .calibration import FOLDER as CALIBRATION_FOLDER
from .calibration import conductivities as resolve_conductivities
from .cellmodel import CellModel, build_cell_model, build_regions, state_index
from .config import Config, ConfigError, config_warnings, ms
from .fields import lookup_field
from .geometry import CLIGeometry, build_conductivity, build_geometry, mesh_unit
from .log import add_logfile_handler, remove_logfile_handlers
from .overrides import dump_config, legacy_defaults_hint, physics_hash
from .solvers import build_ode, build_pde, check_backends_available, ode_space, with_foot
from .sources import Recipe, config_recipe
from .stimulus import StimulusSet, build_stimuli

logger = logging.getLogger(__name__)

#: The io4dolfinx backend of results.h5 and restart.h5.
IO_BACKEND = "h5py"
RESULTS = "results.h5"
#: The attributes of ``results.h5`` holding the calibrated conductivities (S/m)
CONDUCTIVITY_ATTRIBUTES = "conductivity"
RESTART = "restart.h5"
RESTART_META = "restart.json"
#: Key of beat's entry in restart.json, as pulse's is ``"mechanics"``, so that one driver can
#: keep every library's checkpoint metadata side by side.
NAMESPACE = "ep"
RUN_META = "run.json"
PERFORMANCE = "performance.json"
#: io4dolfinx's name for a mesh written without one: the mesh group a fresh run writes.
MESH = "mesh"


class SolverFailure(RuntimeError):
    """The simulation failed at runtime (exit code 2)."""


@dataclass
class Simulation:
    conf: Config
    geo: CLIGeometry
    time: dolfinx.fem.Constant
    #: ``None`` with ``[solver.pde] type = "none"``
    pde: Any
    ode: Any
    solver: SplittingSolver
    cell: CellModel
    stimuli: StimulusSet
    V_ode: Any
    #: The sources of [activation] when the simulation was built, and the hash of the physics then.
    #: Neither is read again: editing the recipe during a run changes nothing of the run.
    recipe: Recipe | None
    physics_hash: str
    #: ``g_il``, ``g_it``, ``g_el``, ``g_et`` the PDE was built with
    conductivities: dict[str, Any] | None = None
    #: The hash of the prepared activation times and the number of ranks they were computed on
    #: (``Prepared``), if the run uses any
    activation_times: dict[str, Any] | None = None
    #: The mesh group of results.h5 and restart.h5 this build writes (see :func:`mesh_name`).
    mesh: str = MESH

    @property
    def v(self) -> dolfinx.fem.Function:
        """The transmembrane potential (:attr:`beat.monodomain_solver.SplittingSolver.v`)."""
        return self.solver.v


# Everything beat itself writes into an output folder (``beat run``: results, restarts,
# metadata, logs; ``beat post``: ``post/``). --overwrite deletes exactly these and nothing else,
# since the output folder may well be the config's own directory, holding the user's
# config.toml/.ode files.
_ARTIFACT_NAMES = (
    RESULTS,
    RESTART,
    RESTART_META,
    RUN_META,
    f"{Path(RESULTS).stem}.merging.h5",  # merge_meshes' temporary files, if one was killed
    f"{Path(RESTART).stem}.merging.h5",
    "config.resolved.toml",
    PERFORMANCE,
    "output.log",
    "output_all_cpus.log",
    "post",
)
# The content-hashed caches (``cell_model_<hash>.py``, ``init_states/``, ``calibration/`` and
# ``activation/``) are beat's too but are *kept* by --overwrite: they are always valid for their
# hash, and they are built (as part of validating the config) before the old results are wiped.
_CACHE_NAMES = ("init_states", CALIBRATION_FOLDER, PREPARED_FOLDER)
_CACHE_GLOBS = ("cell_model_*.py",)


def _on_rank0(comm, error_type: type[Exception], fn: Callable[[], Any]) -> None:
    """Run ``fn`` on rank 0 only, and make any failure raise on *every* rank.

    Rank-0-only filesystem work followed by a barrier/collective otherwise deadlocks when rank 0
    raises. A :class:`ConfigError` stays a ConfigError; anything else is raised as
    ``error_type`` with the same message (chained to the original on rank 0).
    """
    original: Exception | None = None
    error: tuple[bool, str] | None = None
    if comm.rank == 0:
        try:
            fn()
        except Exception as e:  # noqa: BLE001 - re-raised on every rank below
            original = e
            error = (isinstance(e, ConfigError), str(e) or repr(e))
    error = comm.bcast(error, root=0)
    if error is None:
        return
    is_config, message = error
    exc: Exception = ConfigError(message) if is_config else error_type(message)
    raise exc from original


def _write_json(path: Path, data: dict, comm) -> None:
    def write() -> None:
        tmp = path.with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(data, indent=2))
        os.replace(tmp, path)

    _on_rank0(comm, OSError, write)


def _remove_artifacts(folder: Path) -> None:
    paths = [folder / name for name in _ARTIFACT_NAMES]
    for p in paths:
        if p.is_dir() and not p.is_symlink():
            shutil.rmtree(p)
        elif p.exists() or p.is_symlink():
            p.unlink()


def read_restart_meta(folder: Path) -> dict[str, Any]:
    """The checkpoint metadata in ``folder/restart.json``.

    Returns the ``"ep"`` entry. beat 0.7.1/0.7.2 wrote the same keys at the top level, so a
    file without an ``"ep"`` key is returned as it is.
    """
    data = json.loads((folder / RESTART_META).read_text())
    if NAMESPACE in data:
        return data[NAMESPACE]
    return data


_MESH_GROUP = re.compile(rf"^{MESH}(-[1-9][0-9]*)?$")


def mesh_name(index: int) -> str:
    """The mesh group the ``index``-th restart writes; 0, a fresh run, writes :data:`MESH`.

    See the module docstring for why a restart never appends to an earlier build's group.
    """
    return MESH if index == 0 else f"{MESH}-{index}"


def _mesh_index(name: str) -> int:
    return 0 if name == MESH else int(name.removeprefix(f"{MESH}-"))


def mesh_names(path: Path, comm) -> list[str]:
    """The mesh groups (:func:`mesh_name`) of the io4dolfinx file ``path``, in the order they
    were written, as rank 0 sees them; none if there is no such file.

    io4dolfinx has no call that lists them, so they are read from the file's top-level groups,
    which its h5py backend names after the meshes.
    """

    def local() -> list[str]:
        if not path.exists():
            return []
        with h5py.File(path, "r") as f:
            names = [name for name in f.keys() if _MESH_GROUP.match(name)]
        return sorted(names, key=_mesh_index)

    result: tuple[list[str], str | None] = ([], None)
    if comm.rank == 0:
        try:
            result = (local(), None)
        except Exception as e:  # noqa: BLE001 - raised on every rank below
            result = ([], f"Cannot read the meshes in {path}: {e!r}")
    names, error = comm.bcast(result, root=0)
    if error is not None:
        raise OSError(error)
    return names


def _next_mesh_index(folder: Path, comm) -> int:
    """The index (:func:`mesh_name`) a restart in ``folder`` writes under: one past every mesh
    group already in results.h5 and restart.h5. A restart killed before writing anything leaves
    no group, and the next one reuses its index."""
    used = [_mesh_index(m) for f in (RESULTS, RESTART) for m in mesh_names(folder / f, comm)]
    return max(used, default=-1) + 1


def result_steps(folder: Path, comm, name: str = "v") -> list[tuple[float, str]]:
    """Every saved time of ``name`` in the output ``folder``'s results.h5, sorted, each with the
    mesh group holding it (a later group wins, should two hold the same time)."""
    path = folder / RESULTS
    steps: dict[float, str] = {}
    for mesh in mesh_names(path, comm):
        for t in np.unique(stored_times(path, comm, name, mesh)):
            steps[float(t)] = mesh
    return sorted(steps.items())


def read_result_times(folder: Path, comm, name: str = "v") -> np.ndarray:
    """Sorted, unique saved times of ``name`` in the output ``folder``, over every mesh group."""
    return np.array([t for t, _ in result_steps(folder, comm, name)], dtype=float)


def stored_times(path: Path, comm, name: str, mesh: str = MESH) -> np.ndarray:
    """Every timestamp of ``name`` under the mesh group ``mesh`` of the io4dolfinx file
    ``path``, as stored.

    Empty if that group does not hold ``name``: the h5py backend raises ``KeyError`` for a name
    (or mesh) it never wrote, where adios2 returned no timestamps. Any other failure propagates.
    """
    try:
        times = io4dolfinx.read_timestamps(
            filename=path,
            comm=comm,
            function_name=name,
            backend=IO_BACKEND,
            mesh_name=mesh,
        )
    except KeyError:
        return np.zeros(0)
    return np.asarray(times, dtype=float)


def merging_path(path: Path) -> Path:
    """The temporary file :func:`merge_meshes` writes before it replaces ``path``."""
    return path.with_name(f"{path.stem}.merging.h5")


def merge_meshes(
    path: Path,
    comm,
    function: Callable[[str], dolfinx.fem.Function],
) -> bool:
    """Gather every mesh group of the io4dolfinx file ``path`` into one, :data:`MESH`.

    ``function(name)`` gives a Function on the current build of the mesh to read ``name`` into.
    Every stored time of every function is read through the group that wrote it (a later group
    wins a time two hold) and written, in this build's numbering, to :func:`merging_path`,
    which then replaces ``path``. The values are only renumbered, so they stay bit for bit the
    same. A merge killed partway leaves ``path`` as it was. Returns whether ``path`` had more
    than one group to merge.
    """
    meshes = mesh_names(path, comm)
    if len(meshes) <= 1:
        return False
    tmp = merging_path(path)
    _on_rank0(comm, OSError, lambda: tmp.unlink(missing_ok=True))
    names = sorted(
        {
            name
            for mesh in meshes
            for name in io4dolfinx.read_function_names(
                path,
                comm,
                backend=IO_BACKEND,
                mesh_name=mesh,
            )
        },
    )
    for name in names:
        steps: dict[float, str] = {}
        for mesh in meshes:
            for t in np.unique(stored_times(path, comm, name, mesh)):
                steps[float(t)] = mesh
        f = function(name)
        for t, mesh in sorted(steps.items()):
            io4dolfinx.read_function(
                path,
                f,
                time=t,
                name=name,
                backend=IO_BACKEND,
                mesh_name=mesh,
            )
            io4dolfinx.write_function(
                tmp,
                f,
                time=t,
                name=name,
                backend=IO_BACKEND,
                on_input_mesh=True,
            )
    _on_rank0(comm, OSError, lambda: os.replace(tmp, path))
    return True


def _compare_with(conf: Config) -> str:
    """Where to look when the physics differ from those of the run in ``output.folder``."""
    text = f"Compare with {conf.output.folder / 'config.resolved.toml'}"
    if conf.activation is not None and conf.activation.file is not None:
        text += (
            f", and check activation.file ({conf.activation.file}), of which it holds only the path"
        )
    return text + "."


def _restart_refusal(conf: Config, recorded_hash: str) -> str:
    return (
        "Cannot restart: the physics settings differ from the original run "
        "(only solver.end_time/num_beats/BCL, [output] and [postprocess] may change). "
        + _compare_with(conf)
        + legacy_defaults_hint(conf, recorded_hash)
    )


def _output_decision(conf: Config, restart: bool, overwrite: bool) -> tuple[str, str]:
    """Decide (on one rank, from the filesystem) what :func:`prepare_output` must do.

    Returns ``("error", message)``, ``("restart", "")``, ``("wipe", "")`` or ``("create", "")``.
    """
    folder = conf.output.folder
    no_checkpoint = (
        f"no restart checkpoint exists yet in {folder} (no {RESTART_META}; the run stopped "
        "before its first checkpoint); use --overwrite to start over"
    )
    if restart:
        if not (folder / RESTART_META).is_file():
            return "error", f"Cannot restart: {no_checkpoint}"
        meta = read_restart_meta(folder)
        try:
            current = physics_hash(conf)
        except ConfigError as e:
            return "error", str(e)
        if meta.get("physics_hash") != current:
            return "error", _restart_refusal(conf, meta.get("physics_hash", ""))
        return "restart", ""
    if (folder / RESULTS).exists() or (folder / RESTART_META).exists():
        if not overwrite:
            if not (folder / RESTART_META).exists():
                return (
                    "error",
                    f"Output folder {folder} already contains results, but {no_checkpoint}",
                )
            return "error", (
                f"Output folder {folder} already contains results. Use --overwrite to replace "
                "them or --restart to continue the run."
            )
        return "wipe", ""
    return "create", ""


def decide_output(conf: Config, restart: bool, overwrite: bool, comm) -> str:
    """Decide what to do with ``conf.output.folder`` without touching it.

    The decision is made on rank 0 only and broadcast, so that every rank raises the same
    :class:`ConfigError` together (never one rank raising while the others wait in a barrier).
    Returns ``"restart"``, ``"wipe"`` or ``"create"`` for :func:`apply_output`.
    """
    decision = None
    if comm.rank == 0:
        try:
            decision = _output_decision(conf, restart, overwrite)
        except Exception as e:  # e.g. a corrupt restart.json: must not raise on rank 0 alone
            decision = ("error", f"Cannot prepare output folder {conf.output.folder}: {e!r}")
    action, message = comm.bcast(decision, root=0)
    if action == "error":
        raise ConfigError(message)
    return action


def apply_output(conf: Config, action: str, comm) -> None:
    """Carry out :func:`decide_output`'s ``action``: create the folder, and for ``"wipe"``
    delete only beat's own artifacts (see ``_ARTIFACT_NAMES``), never other files."""
    if action == "restart":
        return
    folder = conf.output.folder

    def prepare() -> None:
        if action == "wipe":
            _remove_artifacts(folder)
        folder.mkdir(parents=True, exist_ok=True)

    try:
        _on_rank0(comm, ConfigError, prepare)
    except ConfigError as e:
        raise ConfigError(f"Cannot prepare output folder {folder}: {e}") from e


def prepare_output(conf: Config, restart: bool, overwrite: bool, comm) -> None:
    """Validate/prepare ``conf.output.folder`` for a fresh run, an overwrite or a restart."""
    apply_output(conf, decide_output(conf, restart, overwrite, comm), comm)


def build_simulation(
    conf: Config,
    comm=MPI.COMM_WORLD,
    monitor=None,
    *,
    prepare: bool = True,
    restart: bool = False,
) -> Simulation:
    """Build every model/solver the run needs.

    ``prepare=False`` refuses a ``type = "file"`` geometry or prepared activation times that are
    missing or out of date, instead of building them. A ``restart`` never computes activation
    times: it continues with the times the run started with, or is refused.

    ``check_backends_available`` must run before *any* UFL form is processed: Irksome has to be
    imported before UFL forms are built (import-order requirement), and a missing optional
    backend should surface as a ConfigError before any expensive set-up.
    """
    check_backends_available(conf.solver, comm)
    recipe = config_recipe(conf)
    # The geometry first: the cell model's caches go into the output folder, which a run that
    # `--no-prepare` refuses must not create.
    geo = build_geometry(conf.geometry, comm, prepare=prepare)
    prepared = ensure_prepared(conf, recipe, geo, comm, prepare=prepare, restart=restart)
    method = None if conf.activation is None else conf.activation.method
    t_a = None
    if method == "eikonal":
        assert recipe is not None  # config_recipe
        t_a = activation_times(conf, recipe, geo, comm, prepared)
    # Not before: the hash of a geometry file depends on the unit it records.
    physics = physics_hash(conf, recipe)
    V_ode = ode_space(geo.mesh)
    layers = conf.cell.layers
    field = None
    if layers is not None and layers.source == "field":
        field = lookup_field(layers.field, conf, geo, comm)
    regions = build_regions(conf.cell, geo, V_ode, field)
    cell = build_cell_model(conf.cell, conf.output.folder, comm, region_ids=regions.ids)
    for name in conf.output.fields:
        state_index(cell, name)
    node_parameters = None
    if method == "prescribed":
        node_parameters = prescribed_parameters(conf, geo, cell, comm, regions.markers)
    elif method is not None:
        warn_of_cell_stimulus(cell, conf.cell)
    unit = mesh_unit(conf, geo)
    time = dolfinx.fem.Constant(geo.mesh, dolfinx.default_scalar_type(0.0))
    stimuli = build_stimuli(
        conf,
        recipe,
        geo,
        time,
        unit,
        conf.solver.t_end_ms(),
        comm=comm,
        prepared=prepared,
    )
    g = resolve_conductivities(conf, geo, comm, cell)
    M = build_conductivity(conf.ep, geo, conf.geometry.fibers, g)
    C_m = conf.ep.C_m.to(f"uF/{unit}**2").magnitude
    pde: Any = None
    if conf.solver.pde.type != "none":
        pde = build_pde(conf.solver, geo.mesh, time, M, stimuli, C_m=C_m, monitor=monitor)
    v_pde = None if pde is None else pde.v
    cells = build_ode(
        conf.solver,
        cell,
        regions.markers,
        geo.mesh,
        v_pde,
        time,
        monitor=monitor,
        node_parameters=node_parameters,
    )
    ode: ODESolver = cells
    if t_a is not None:
        assert conf.activation is not None
        ode = with_foot(cells, t_a, conf.activation)
    # SolverConfig's validator always resolves merge_half_steps to a bool
    assert conf.solver.merge_half_steps is not None
    solver = SplittingSolver(
        pde=pde,
        ode=ode,
        splitting=conf.solver.splitting,
        merge_half_steps=conf.solver.merge_half_steps,
        monitor=monitor or NullMonitor(),
    )
    return Simulation(
        conf=conf,
        geo=geo,
        time=time,
        pde=pde,
        ode=ode,
        solver=solver,
        cell=cell,
        stimuli=stimuli,
        V_ode=V_ode,
        recipe=recipe,
        physics_hash=physics,
        conductivities=g,
        activation_times=(
            None if prepared is None else {"sha256": prepared.times, "ranks": prepared.ranks}
        ),
    )


def _write(sim: Simulation, path: Path, f: dolfinx.fem.Function, t: float, name: str) -> None:
    """Write ``f`` at ``t`` to ``path``, under this build's mesh group (see :func:`mesh_name`)."""
    io4dolfinx.write_function(
        path,
        f,
        time=t,
        name=name,
        backend=IO_BACKEND,
        mesh_name=sim.mesh,
        on_input_mesh=True,
    )


def _save_results(sim: Simulation, t: float) -> None:
    path = sim.conf.output.folder / RESULTS
    _write(sim, path, sim.v, t, "v")
    if sim.conf.output.fields:
        funcs = sim.ode.states_to_dolfin(sim.cell.state_names)
        for name in sim.conf.output.fields:
            _write(sim, path, funcs[sim.cell.state_names.index(name)], t, name)


def _write_restart(sim: Simulation, t: float, step: int, write_data: bool = True) -> None:
    """Write a checkpoint at ``t`` under this build's mesh group of restart.h5 and point
    restart.json at it.

    ``write_data=False`` only updates restart.json: used when that group already holds a
    complete checkpoint at ``t``. The functions it already holds at ``t`` are skipped, since
    io4dolfinx's h5py backend refuses a second write at a stored timestamp. Either way the
    stored data is the same state.
    """
    folder = sim.conf.output.folder
    functions = sim.solver.restart_functions(sim.cell.state_names)
    if write_data:
        path = folder / RESTART
        comm = sim.geo.mesh.comm
        tol = 1e-9 * ms(sim.conf.solver.dt)
        for name, f in functions:
            stored = stored_times(path, comm, name, sim.mesh) if path.exists() else np.zeros(0)
            if np.any(np.abs(stored - t) < tol):
                continue
            _write(sim, path, f, t, name)
    # restart.json is written last (atomically): it only ever points at a complete checkpoint.
    _write_json(
        folder / RESTART_META,
        {
            NAMESPACE: {
                "t": t,
                "step": step,
                "mesh": sim.mesh,
                "physics_hash": sim.physics_hash,
                "activation_times": sim.activation_times,
                "functions": [name for name, _ in functions],
                "state_names": sim.cell.state_names,
                "solver": sim.solver.restart_metadata(),
            },
        },
        sim.geo.mesh.comm,
    )


def _check_restart_physics(sim: Simulation) -> None:
    """Refuse to continue a checkpoint with other physics than its own.

    decide_output has compared them already, but it and build_simulation each read
    activation.file: an edit in between must not go unseen.
    """
    recorded = read_restart_meta(sim.conf.output.folder).get("physics_hash", "")
    if sim.geo.mesh.comm.allreduce(recorded != sim.physics_hash, op=MPI.LOR):
        raise ConfigError(_restart_refusal(sim.conf, recorded))


def _check_restart_activation(sim: Simulation) -> None:
    """Refuse to continue a checkpoint with other prepared activation times than its own.

    The physics hash does not see them: prepared again after the checkpoint, on another number of
    ranks or by another beat, they may differ although the config is the same.
    """
    folder, used = sim.conf.output.folder, sim.activation_times
    recorded = read_restart_meta(folder).get("activation_times")
    if used is None or recorded is None:  # none are used, or a checkpoint without the hash
        return
    if sim.geo.mesh.comm.allreduce(recorded["sha256"] != used["sha256"], op=MPI.LOR):
        raise ConfigError(
            f"Cannot restart: the activation times were prepared again since the run in {folder} "
            f"started, on {used['ranks']} MPI ranks (the run's own: {recorded['ranks']}), and may "
            "differ. Put the original file back; or delete the new one and run `beat activation` "
            f"on {recorded['ranks']} ranks; or start the run again",
        )


def _recorded_conductivities(path: Path, comm) -> dict[str, float] | None:
    """The calibrated conductivities (S/m) a run recorded in its results file ``path``; None if
    there are none, or no file."""
    found: dict[str, float] = {}

    def read() -> None:
        if not path.exists():
            return
        try:
            recorded = io4dolfinx.read_attributes(
                path,
                MPI.COMM_SELF,
                CONDUCTIVITY_ATTRIBUTES,
                backend=IO_BACKEND,
            )
        except KeyError:  # killed before it wrote them, or between a merge and writing them again
            return
        found.update({k: float(np.ravel(v)[0]) for k, v in recorded.items()})

    _on_rank0(comm, OSError, read)
    return comm.bcast(found, root=0) or None


def _check_restart_conductivities(sim: Simulation) -> None:
    """Refuse to continue a run with other calibrated conductivities than it recorded.

    The physics hash holds the targets of the calibration, not its result, which another version
    of beat may find differently.
    """
    if sim.conf.ep.conductivity.calibrate is None:
        return
    assert sim.conductivities is not None
    path = sim.conf.output.folder / RESULTS
    recorded = _recorded_conductivities(path, sim.geo.mesh.comm)
    if recorded is None:
        return
    now = {k: float(v.to("S/m").magnitude) for k, v in sim.conductivities.items()}
    differ = [
        f"{k} {recorded.get(k, np.nan):.6g} (now {g:.6g})"
        for k, g in now.items()
        if not abs(recorded.get(k, np.nan) - g) <= 1e-6 * abs(g)
    ]
    if differ:
        raise ConfigError(
            f"Cannot restart: the conductivities (S/m) recorded in {path} were calibrated "
            f"differently, probably by another version of beat: {', '.join(differ)}. The run "
            "cannot go on with other conductivities: start the run again, with --overwrite",
        )


def _load_restart(sim: Simulation) -> tuple[int, float, np.ndarray]:
    """Restore the PDE and ODE state from the latest checkpoint.

    This is all the state the splitting scheme carries between steps: every step starts from
    the ODE states (``ode.step``), then overwrites the PDE state with the ODE's ``v``
    (``ode_to_pde``) and the PDE's previous value with that (``pde.assign_previous``). The PDE
    state is still read (and ``assign_previous`` called, as ``SplittingSolver`` does
    on construction) so the restored model is consistent before the first step too.
    """
    folder = sim.conf.output.folder
    comm = sim.geo.mesh.comm
    meta = read_restart_meta(folder)
    if meta["state_names"] != sim.cell.state_names:
        raise ConfigError(
            f"Cannot restart: checkpoint states {meta['state_names']} differ from the cell "
            f"model's {sim.cell.state_names}",
        )
    t = float(meta["t"])
    path = folder / RESTART
    tol = 1e-9 * ms(sim.conf.solver.dt)
    # restart.h5 may hold several checkpoints (checkpoint_every); pick the one restart.json
    # names by its exact stored timestamp (avoids float-equality surprises), but refuse to
    # silently fall back to a *different* checkpoint. Every rank reads the same file, so every
    # rank raises together. beat <= 0.17 did not name the mesh group: it wrote only MESH.
    mesh = meta.get("mesh", MESH)
    stored = stored_times(path, comm, "v", mesh)
    if stored.size == 0 and mesh != MESH:
        # A run killed between merging restart.h5 (merge_meshes) and rewriting restart.json:
        # the checkpoint is in MESH now.
        mesh, stored = MESH, stored_times(path, comm, "v", MESH)
    if stored.size == 0 or np.min(np.abs(stored - t)) >= tol:
        raise ConfigError(
            f"Cannot restart: {path} has no checkpoint at t={t} ms named by "
            f"{folder / RESTART_META} (stored: {sorted(set(stored.tolist()))})",
        )
    t_file = float(stored[np.argmin(np.abs(stored - t))])
    functions = sim.solver.restart_functions(sim.cell.state_names)
    for name, f in functions:
        io4dolfinx.read_function(
            path,
            f,
            time=t_file,
            name=name,
            backend=IO_BACKEND,
            mesh_name=mesh,
        )
        f.x.scatter_forward()
    sim.solver.load_restart(functions, meta.get("solver"))
    logger.info(f"Restarting from t={t} ms (step {meta['step']})")
    # This build may number the mesh differently from the one that wrote the files: write
    # under a new mesh group, which holds no checkpoint yet.
    sim.mesh = mesh_name(_next_mesh_index(folder, comm))
    return int(meta["step"]), t, np.zeros(0)


def _merge_outputs(sim: Simulation) -> None:
    """Gather results.h5 and restart.h5 into one mesh group each (see :func:`merge_meshes`)
    and point restart.json at the merged checkpoint."""
    folder = sim.conf.output.folder
    comm = sim.geo.mesh.comm

    def result(name: str) -> dolfinx.fem.Function:
        # Everything but v in results.h5 is an ODE state (output.fields), on the ODE space.
        space = sim.v.function_space if name == "v" else sim.V_ode
        return dolfinx.fem.Function(space)

    spaces = {
        name: f.function_space for name, f in sim.solver.restart_functions(sim.cell.state_names)
    }

    def checkpoint(name: str) -> dolfinx.fem.Function:
        if name not in spaces:
            raise SolverFailure(f"Cannot merge {folder / RESTART}: unexpected function {name!r}")
        return dolfinx.fem.Function(spaces[name])

    merge_meshes(folder / RESULTS, comm, result)
    if merge_meshes(folder / RESTART, comm, checkpoint) and (folder / RESTART_META).exists():
        meta = read_restart_meta(folder)
        meta["mesh"] = MESH
        _write_json(folder / RESTART_META, {NAMESPACE: meta}, comm)
    sim.mesh = MESH


def run(
    conf: Config,
    comm=MPI.COMM_WORLD,
    restart: bool = False,
    overwrite: bool = False,
    prepare: bool = True,
) -> Path:
    """Run the simulation described by ``conf``; return the output folder.

    ``prepare=False`` (``--no-prepare``) refuses a geometry file or prepared activation times that
    are missing or stale instead of building them. A ``restart`` refuses such times too.

    Raises :class:`ConfigError` (exit code 1) for configuration problems and
    :class:`SolverFailure` (exit code 2) for anything failing at runtime.

    The whole simulation (cell model, geometry, markers, stimuli, solvers) is built -- i.e. the
    config is fully validated -- *before* ``--overwrite`` deletes anything, so an invalid config
    never costs the previous run's results. Setup errors leave ``run.json`` untouched.
    """
    action = decide_output(conf, restart=restart, overwrite=overwrite, comm=comm)
    folder = conf.output.folder
    paced = conf.activation is not None and conf.activation.period is not None
    if conf.solver.num_beats is not None and not paced:
        logger.warning(
            f"solver.num_beats/BCL only set the run length ({conf.solver.t_end_ms()} ms); BCL "
            "does not pace the tissue and [activation] has no period. Set activation.period "
            "(e.g. equal to BCL) to pace every beat.",
        )
    for warning in config_warnings(conf):
        logger.warning(warning)
    monitor = PerformanceMonitor(comm=comm) if conf.output.performance else None
    try:
        sim = build_simulation(conf, comm, monitor=monitor, prepare=prepare, restart=restart)
        if restart:
            _check_restart_physics(sim)
            _check_restart_activation(sim)
            _check_restart_conductivities(sim)
    except (ConfigError, SolverFailure):
        raise
    except Exception as e:
        raise SolverFailure(f"Setting up the simulation failed: {e!r}") from e
    apply_output(conf, action, comm)
    add_logfile_handler(folder, comm=comm)
    try:
        return _run(sim, comm, restart, monitor)
    finally:
        remove_logfile_handlers()


def _write_conductivities(path: Path, conductivities: dict[str, Any], comm) -> None:
    """Write the calibrated conductivities (S/m) as the attributes of ``path``.

    io4dolfinx's h5py backend opens the file "w" or "a" by whether each rank sees it, so whether
    it exists is decided on rank 0: a missing file is created there alone.
    """
    values = {k: np.array([float(v.to("S/m").magnitude)]) for k, v in conductivities.items()}
    exists = comm.bcast(path.exists() if comm.rank == 0 else None, root=0)
    if exists:
        io4dolfinx.write_attributes(path, comm, CONDUCTIVITY_ATTRIBUTES, values, backend=IO_BACKEND)
        return
    error: str | None = None
    if comm.rank == 0:
        try:
            io4dolfinx.write_attributes(
                path,
                MPI.COMM_SELF,
                CONDUCTIVITY_ATTRIBUTES,
                values,
                backend=IO_BACKEND,
            )
        except Exception as e:  # noqa: BLE001 - raised on every rank below
            error = f"could not write the calibrated conductivities into {path}: {e}"
    error = comm.bcast(error, root=0)
    if error is not None:
        raise OSError(error)


def _run(sim: Simulation, comm, restart: bool, monitor) -> Path:
    conf = sim.conf
    folder = conf.output.folder
    _on_rank0(comm, OSError, lambda: dump_config(conf, folder / "config.resolved.toml"))

    def remove_stale_merges() -> None:  # left by a run killed while merging (merge_meshes)
        for name in (RESULTS, RESTART):
            merging_path(folder / name).unlink(missing_ok=True)

    _on_rank0(comm, OSError, remove_stale_merges)
    from .. import __version__

    record: dict[str, Any] = {
        "beat": __version__,
        "dolfinx": dolfinx.__version__,
        "n_ranks": comm.size,
        "start": datetime.datetime.now().isoformat(),
        "restart": restart,
        "physics_hash": sim.physics_hash,
        "status": "running",
    }
    calibrated = sim.conductivities if conf.ep.conductivity.calibrate is not None else None
    if calibrated is not None:
        # the calibrated conductivities (S/m), which the config does not hold, beside the
        # results they produced, where `beat post` reads them
        _write_conductivities(folder / RESULTS, calibrated, comm)
    _write_json(folder / RUN_META, record, comm)

    try:
        _time_loop(sim, restart)
        _merge_outputs(sim)
        if calibrated is not None:
            # merge_meshes rewrites results.h5 with the functions alone
            _write_conductivities(folder / RESULTS, calibrated, comm)
    except Exception as e:
        record["status"] = "failed"
        record["error"] = str(e) if isinstance(e, ConfigError) else repr(e)
        _write_json(folder / RUN_META, record, comm)
        if isinstance(e, (ConfigError, SolverFailure)):
            raise
        raise SolverFailure(str(e)) from e

    record["status"] = "finished"
    record["end"] = datetime.datetime.now().isoformat()
    _write_json(folder / RUN_META, record, comm)
    if monitor is not None:
        monitor.display_summary()
        monitor.save_summary(folder / PERFORMANCE)
    logger.info(f"Simulation finished. Results in {folder}")
    return folder


def _time_loop(sim: Simulation, restart: bool) -> None:
    conf = sim.conf
    dt = ms(conf.solver.dt)
    n_steps = round(conf.solver.t_end_ms() / dt)
    save_stride = max(1, round(ms(conf.output.save_every) / dt))
    ckpt_every = ms(conf.output.checkpoint_every)
    ckpt_stride = round(ckpt_every / dt) if ckpt_every > 0 else 0
    comm = sim.geo.mesh.comm

    step0, last_saved, checkpoints = 0, -np.inf, np.zeros(0)
    if restart:
        step0, _, checkpoints = _load_restart(sim)
        saved = result_steps(conf.output.folder, comm)
        if saved:
            last_saved = saved[-1][0]
        if step0 >= n_steps:
            logger.info("Nothing to do: the restart point is at or beyond the end time")
            return

    def maybe_save(step: int) -> None:
        nonlocal last_saved
        t = step * dt
        # Never write a timestamp already in results.h5: io4dolfinx's h5py backend refuses it.
        if t > last_saved + 1e-9 * dt:
            _save_results(sim, t)
            last_saved = t

    def checkpoint(step: int) -> None:
        nonlocal checkpoints
        t = step * dt
        # Never rewrite a checkpoint restart.h5 already holds (see _write_restart). Membership,
        # not "<= last": checkpoint_every may differ from the original run's, and restart.json
        # must only ever name a timestamp that is actually in restart.h5.
        exists = bool(np.any(np.abs(checkpoints - t) < 1e-9 * dt))
        _write_restart(sim, t, step, write_data=not exists)
        checkpoints = np.append(checkpoints, t)

    tic = perf_counter()
    for step in range(step0, n_steps):
        if step % save_stride == 0:
            sim.solver.synchronize()
            maybe_save(step)
        t = step * dt
        sim.time.value = t  # type: ignore[assignment]
        for update in sim.stimuli.updates:
            update()
        sim.solver.step((t, t + dt))
        # Collective check: every rank must agree, so no rank raises alone.
        finite = bool(np.all(np.isfinite(sim.v.x.array)))
        if not comm.allreduce(finite, op=MPI.LAND):
            raise SolverFailure(f"Non-finite transmembrane potential at t={t + dt} ms")
        if ckpt_stride and (step + 1) % ckpt_stride == 0 and step + 1 < n_steps:
            sim.solver.synchronize()
            checkpoint(step + 1)
        if (step + 1) % conf.output.log_every == 0:
            elapsed = perf_counter() - tic
            rate = (step + 1 - step0) / elapsed
            logger.info(
                f"t={(step + 1) * dt:.3f} ms  step {step + 1}/{n_steps}  "
                f"{rate:.1f} steps/s  ETA {(n_steps - step - 1) / rate:.0f} s",
            )
    sim.solver.synchronize()
    maybe_save(n_steps)
    checkpoint(n_steps)
