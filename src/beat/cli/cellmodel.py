"""gotranx code generation (cached), per-region parameters and steady-state initial states."""

import hashlib
import json
import logging
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable

from mpi4py import MPI

import dolfinx
import numpy as np

from ..utils import expand_layer, expand_layer_biv
from .config import CellConfig, ConfigError, FieldRef, ms
from .geometry import CLIGeometry, default_endo_markers, get_marker

if TYPE_CHECKING:
    from .fields import Field

logger = logging.getLogger(__name__)


@dataclass
class CellModel:
    module: dict
    fun: Callable
    state_names: list[str]
    v_index: int
    init_states: dict[int, np.ndarray]
    parameters: dict[int, np.ndarray]
    region_ids: dict[str, int]
    ode_file: Path
    """Source ``.ode`` file ``module``/``fun`` were generated from.

    Kept so a consumer that needs a *different* code-generation backend from the same ODE --
    e.g. ``beat.cli.solvers`` building the continuous-time UFL right-hand side the Irksome ODE
    backend needs, as opposed to ``fun``'s discrete-time stepping scheme -- can regenerate from
    it without threading ``CellConfig``/``cache_dir`` through every solver-builder signature.
    """
    scheme: str = ""
    """``cell.scheme``, the scheme ``fun`` is; ``c_step`` compiles the same one."""


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    tmp.write_text(text)
    os.replace(tmp, path)


def load_module(cell: CellConfig, cache_dir: Path, comm: MPI.Intracomm = MPI.COMM_WORLD) -> dict:
    """Generate (or reuse a cached) gotranx python module for ``cell.ode_file``.

    The codegen itself only runs on rank 0 (and only when the cache is missing); any failure
    there is broadcast to every rank so they all raise ``ConfigError`` together instead of the
    other ranks deadlocking at a barrier/read that rank 0 never reaches.
    """
    import gotranx

    if not cell.ode_file.is_file():
        raise ConfigError(f"cell.ode_file {cell.ode_file} does not exist")
    try:
        scheme = gotranx.schemes.Scheme[cell.scheme]
    except KeyError as e:
        options = ", ".join(s.name for s in gotranx.schemes.Scheme)
        raise ConfigError(f"Unknown cell.scheme {cell.scheme!r}; options: {options}") from e

    # Appended only when set, so caches written before cell.stiff_states existed keep their name.
    stiff = json.dumps(cell.stiff_states).encode() if cell.stiff_states else b""
    h = hashlib.sha256(cell.ode_file.read_bytes() + cell.scheme.encode() + stiff).hexdigest()[:16]
    module_path = Path(cache_dir) / f"cell_model_{h}.py"

    error: str | None = None
    if comm.rank == 0 and not module_path.is_file():
        try:
            logger.info(f"Generating cell model code from {cell.ode_file}")
            module_path.parent.mkdir(parents=True, exist_ok=True)
            ode = gotranx.load_ode(cell.ode_file)
            names = [s.name for s in ode.states]
            unknown = sorted(set(cell.stiff_states) - set(names))
            if unknown:
                raise ValueError(f"cell.stiff_states {unknown} are not states; states: {names}")
            code = gotranx.cli.gotran2py.get_code(
                ode,
                scheme=[scheme],
                stiff_states=cell.stiff_states or None,
            )
            _atomic_write(module_path, code)
        except Exception as e:  # noqa: BLE001 - reported as ConfigError on every rank below
            error = f"Failed to generate cell model code from {cell.ode_file}: {e}"
    error = comm.bcast(error, root=0)
    if error is not None:
        raise ConfigError(error)

    module: dict = {}
    exec(compile(module_path.read_text(), str(module_path), "exec"), module)
    return module


def _index(module: dict, kind: str, name: str) -> int:
    try:
        return module[f"{kind}_index"](name)
    except KeyError as e:
        raise ConfigError(f"Cell model has no {kind} named {name!r}") from e


def state_index(model: CellModel, name: str) -> int:
    if name not in model.state_names:
        raise ConfigError(f"Cell model has no state named {name!r}; states: {model.state_names}")
    return model.state_names.index(name)


def _state_names(module: dict) -> list[str]:
    n = len(module["init_state_values"]())
    names: list[str | None] = [None] * n
    for name, i in module["state"].items():
        names[i] = name
    return names  # type: ignore[return-value]


def _steady_state(
    cell: CellConfig,
    module: dict,
    fun: Callable,
    states: np.ndarray,
    params: np.ndarray,
    name: str,
    cache_dir: Path,
    comm: MPI.Intracomm,
) -> np.ndarray:
    ss = cell.steady_state
    assert ss is not None
    key = json.dumps(
        {
            "ode": hashlib.sha256(cell.ode_file.read_bytes()).hexdigest(),
            "scheme": cell.scheme,
            **({"stiff_states": cell.stiff_states} if cell.stiff_states else {}),
            "params": params.tolist(),
            "ss": ss.model_dump(mode="json"),
        },
        sort_keys=True,
    )
    h = hashlib.sha256(key.encode()).hexdigest()[:16]
    path = Path(cache_dir) / "init_states" / f"{name}_{h}.npy"

    # Decided on rank 0 and broadcast (like load_module): a per-rank check could send ranks
    # down different paths around the collective bcast below.
    cached = comm.bcast(path.is_file() if comm.rank == 0 else None, root=0)
    if not cached:
        from ..single_cell import get_steady_state

        error: str | None = None
        if comm.rank == 0:
            try:
                logger.info(f"Computing steady state for region {name!r} ({ss.num_beats} beats)")
                path.parent.mkdir(parents=True, exist_ok=True)
                track_indices = [_index(module, "state", s) for s in ss.track] or None
                result = get_steady_state(
                    fun=fun,
                    init_states=states,
                    parameters=params,
                    outdir=path.parent / name,
                    # get_steady_state's BCL is annotated int but only ever used as a plain
                    # number (np.arange/multiplication), so a ms-converted float is safe here.
                    BCL=ms(ss.BCL),  # type: ignore[arg-type]
                    nbeats=ss.num_beats,
                    dt=ms(ss.dt),
                    track_indices=track_indices,
                )
                tmp = path.with_suffix(f".tmp{os.getpid()}.npy")
                np.save(tmp, result)
                os.replace(tmp, path)
            except Exception as e:  # noqa: BLE001 - reported as ConfigError on every rank below
                error = f"Failed to compute steady state for region {name!r}: {e}"
        error = comm.bcast(error, root=0)
        if error is not None:
            raise ConfigError(error)

    return np.load(path)


def _safe_name(name: str) -> str:
    """``name`` as part of a file name: letters, digits, ``.``, ``-`` and ``_`` only."""
    return re.sub(r"[^A-Za-z0-9.\-_]", "_", name)


def _field_values_on(name: str, field: "Field", V: dolfinx.fem.FunctionSpace) -> np.ndarray:
    """The field's values at every dof of the ODE space ``V`` (ghosts included)."""
    fs = field.function.function_space
    try:
        element = fs.element.basix_element
    except RuntimeError as e:  # a quadrature (or mixed) element has no Basix element
        raise ConfigError(
            f"field {name!r} is a cell parameter, which needs a scalar P1 field; "
            f"it is not a Lagrange field ({e})",
        ) from e
    if element.discontinuous or element.degree != 1 or fs.dofmap.index_map_bs != 1:
        bs = fs.dofmap.index_map_bs
        shape = f"a vector (block size {bs})" if bs != 1 else "scalar"
        kind = "discontinuous" if element.discontinuous else "continuous"
        raise ConfigError(
            f"field {name!r} is a cell parameter, which needs a scalar P1 field; "
            f"it is {shape}, {kind}, of degree {element.degree}",
        )
    g = dolfinx.fem.Function(V)
    g.interpolate(field.function)
    return np.array(g.x.array, dtype=float)


def _per_node(
    cell: CellConfig,
    module: dict,
    fun: Callable,
    refs: dict[str, str],
    plain: dict[str, float],
    cache_dir: Path,
    comm: MPI.Intracomm,
    fields: "Mapping[str, Field] | None",
    V: dolfinx.fem.FunctionSpace | None,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Per-node ``(n, num_points)`` states and parameters (under the key 0, no markers)."""
    if fields is None or V is None:
        raise ConfigError(
            f"cell.parameters {sorted(refs)} take fields: pass the fields and the ODE space",
        )
    for p in plain:
        _index(module, "parameter", p)
    for p in refs:
        _index(module, "parameter", p)
    used: dict[str, np.ndarray] = {}
    for p, fname in refs.items():
        if fname not in fields:
            raise ConfigError(f"cell.parameters.{p} names the field {fname!r}, which is not given")
        if fname not in used:
            used[fname] = _field_values_on(fname, fields[fname], V)

    base = module["init_parameter_values"](**plain)
    imap = V.dofmap.index_map
    num_points = imap.size_local + imap.num_ghosts
    parameters = np.tile(np.asarray(base, dtype=float)[:, None], (1, num_points))
    states0 = np.asarray(module["init_state_values"](), dtype=float)
    states = np.tile(states0[:, None], (1, num_points))

    categorical = [f for f in used if fields[f].values is not None]
    # A categorical field is its legend value exactly, the value that is paced.
    for f in categorical:
        legend = np.array(sorted((fields[f].values or {}).values()), dtype=float)
        used[f] = legend[np.argmin(np.abs(used[f][:, None] - legend[None, :]), axis=1)]
    for p, fname in refs.items():
        parameters[_index(module, "parameter", p)] = used[fname]

    if cell.steady_state is None:
        return {0: states}, {0: parameters}

    continuous = sorted(f for f in used if fields[f].values is None)
    if continuous:
        raise ConfigError(
            f"cell.steady_state is paced once per value of a categorical field; "
            f"field {continuous[0]!r} is continuous (it has no legend of values)",
        )

    # Find the combinations (collectively: every rank must pace the same set in the same order).
    legends = {f: fields[f].values or {} for f in categorical}
    snapped = np.zeros((num_points, len(categorical)))
    for k, f in enumerate(categorical):
        snapped[:, k] = used[f]
    n_owned = V.dofmap.index_map.size_local
    local = np.unique(snapped[:n_owned], axis=0)
    gathered = np.concatenate(comm.allgather(local), axis=0)
    combos = np.unique(gathered, axis=0)

    for row in combos:
        label = []
        override = dict(plain)
        for k, f in enumerate(categorical):
            legend_names = sorted(n for n, v in legends[f].items() if v == row[k])
            # <field>-<legend name>: a category never shares a stem with a region's cache
            label.append(f"{_safe_name(f)}-{_safe_name(legend_names[0])}")
            for p, fname in refs.items():
                if fname == f:
                    override[p] = float(row[k])
        params = module["init_parameter_values"](**override)
        ss = _steady_state(cell, module, fun, states0, params, "_".join(label), cache_dir, comm)
        at = np.all(snapped == row[None, :], axis=1)
        states[:, at] = np.asarray(ss, dtype=float)[:, None]
    return {0: states}, {0: parameters}


def build_cell_model(
    cell: CellConfig,
    cache_dir: Path,
    comm: MPI.Intracomm = MPI.COMM_WORLD,
    *,
    fields: "Mapping[str, Field] | None" = None,
    V: dolfinx.fem.FunctionSpace | None = None,
) -> CellModel:
    """The cell model, with its initial states and parameters.

    Parameters given as ``{field = name}`` are taken per node from ``fields[name]`` on the ODE
    space ``V`` (a scalar P1 field); the model then holds one entry, key 0, of ``(n, num_points)``
    arrays. With ``cell.steady_state`` each combination of the categorical fields' values is
    paced once.
    """
    module = load_module(cell, cache_dir, comm)
    if cell.scheme not in module:
        raise ConfigError(f"Generated module has no scheme function {cell.scheme!r}")
    fun = module[cell.scheme]
    names = _state_names(module)
    if cell.v_name not in names:
        raise ConfigError(f"cell.v_name {cell.v_name!r} is not a state; states: {names}")

    region_ids = {name: i for i, name in enumerate(cell.region_names())}
    refs = {p: v.field for p, v in cell.parameters.items() if isinstance(v, FieldRef)}
    plain = {p: v for p, v in cell.parameters.items() if not isinstance(v, FieldRef)}
    init_states: dict[int, np.ndarray] = {}
    parameters: dict[int, np.ndarray] = {}
    if refs:
        init_states, parameters = _per_node(
            cell,
            module,
            fun,
            refs,
            plain,
            cache_dir,
            comm,
            fields,
            V,
        )
    else:
        for name, rid in region_ids.items():
            overrides = {
                **plain,
                **(cell.regions[name].parameters if name in cell.regions else {}),
            }
            for p in overrides:
                _index(module, "parameter", p)  # raises ConfigError for unknown names
            params = module["init_parameter_values"](**overrides)
            states = module["init_state_values"]()
            if cell.steady_state is not None:
                states = _steady_state(cell, module, fun, states, params, name, cache_dir, comm)
            init_states[rid] = states
            parameters[rid] = params

    return CellModel(
        module=module,
        fun=fun,
        state_names=names,
        v_index=names.index(cell.v_name),
        init_states=init_states,
        parameters=parameters,
        region_ids=region_ids,
        ode_file=cell.ode_file,
        scheme=cell.scheme,
    )


def c_step(cell: CellModel, threads: int, comm: MPI.Intracomm = MPI.COMM_WORLD) -> Callable:
    """beat's compiled C step of the cell model's scheme, built when called.

    The code is generated and compiled on rank 0 only, and cached by ``beat.c_backend``. It takes
    the same arguments as ``cell.fun`` (2-D per-node parameters included).
    """
    import gotranx

    from .. import c_backend

    ode = gotranx.load_ode(cell.ode_file)
    try:
        return c_backend.from_ode(
            ode,
            scheme=cell.scheme,
            openmp=threads > 1,
            num_threads=threads if threads > 1 else None,
            comm=comm,
        )
    except (RuntimeError, ValueError, KeyError) as e:
        raise ConfigError(f"solver.ode.backend = 'c' could not build the cell step: {e}") from e


def build_region_markers(
    cell: CellConfig,
    geo: CLIGeometry,
    V: dolfinx.fem.FunctionSpace,
) -> dolfinx.fem.Function | None:
    layers = cell.layers
    if layers.method == "none":
        return None

    if layers.method == "transmural":
        if geo.ffun is None:
            raise ConfigError("cell.layers.method = 'transmural' requires facet markers")
        endo = layers.endo_markers or default_endo_markers(geo)
        epi = get_marker(geo, layers.epi_marker)[0]
        ids = [get_marker(geo, m)[0] for m in endo]
        if len(ids) == 1:
            return expand_layer(
                V=V,
                ft=geo.ffun,
                endo_marker=ids[0],
                epi_marker=epi,
                endo_size=layers.endo_size,
                epi_size=layers.epi_size,
                output_mid_marker=0,
                output_endo_marker=1,
                output_epi_marker=2,
            )
        if len(ids) == 2:
            return expand_layer_biv(
                V=V,
                ft=geo.ffun,
                endo_lv_marker=ids[0],
                endo_rv_marker=ids[1],
                epi_marker=epi,
                endo_size=layers.endo_size,
                epi_size=layers.epi_size,
                output_mid_marker=0,
                output_endo_marker=1,
                output_epi_marker=2,
            )
        raise ConfigError("cell.layers.endo_markers must have 1 (LV) or 2 (LV, RV) entries")

    # cell_markers: region i <- geometry cell marker layers.map[region]
    if geo.cfun is None:
        raise ConfigError("cell.layers.method = 'cell_markers' requires cell markers")
    markers = dolfinx.fem.Function(V)
    markers.x.array[:] = -1
    tdim = geo.mesh.topology.dim
    geo.mesh.topology.create_connectivity(tdim, tdim)  # needed by locate_dofs_topological
    for rid, (_region, marker_name) in enumerate(layers.map.items()):
        value, dim = get_marker(geo, marker_name)
        if dim != tdim:
            raise ConfigError(f"Marker {marker_name!r} is not a cell marker (dim {dim})")
        cells = geo.cfun.find(value)
        dofs = dolfinx.fem.locate_dofs_topological(V, tdim, cells)
        markers.x.array[dofs] = rid
    # Collective: uncovered cells may live on some ranks only, and every rank must raise.
    uncovered = bool(np.any(markers.x.array < 0))
    if geo.mesh.comm.allreduce(uncovered, op=MPI.LOR):
        raise ConfigError("cell.layers.map does not cover every mesh cell")
    return markers
