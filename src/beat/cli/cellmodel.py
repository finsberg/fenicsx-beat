"""gotranx code generation (cached), per-region parameters and steady-state initial states."""

import hashlib
import json
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable

from mpi4py import MPI

import dolfinx
import numpy as np

from ..utils import expand_layer, expand_layer_biv
from .config import CellConfig, ConfigError, ms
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


def build_cell_model(
    cell: CellConfig,
    cache_dir: Path,
    comm: MPI.Intracomm = MPI.COMM_WORLD,
    *,
    region_ids: dict[str, int] | None = None,
) -> CellModel:
    """The cell model, with each region's initial states and parameters.

    ``region_ids`` maps each region's name to its marker value (:func:`build_regions`); it
    defaults to ``cell.region_names()`` in order, which needs no mesh unless the regions come
    from a field or the cell tags. Each region takes ``[cell] parameters``, then its own
    ``[cell.regions.<name>]`` overrides, and with ``cell.steady_state`` is paced once.
    """
    module = load_module(cell, cache_dir, comm)
    if cell.scheme not in module:
        raise ConfigError(f"Generated module has no scheme function {cell.scheme!r}")
    fun = module[cell.scheme]
    names = _state_names(module)
    if cell.v_name not in names:
        raise ConfigError(f"cell.v_name {cell.v_name!r} is not a state; states: {names}")

    if region_ids is None:
        known = cell.region_names()
        if known is None:
            source = cell.layers.source if cell.layers is not None else None
            raise ConfigError(
                f"cell.layers.source = {source!r}: the regions are read from the mesh; pass "
                "region_ids (beat.cli.cellmodel.build_regions)",
            )
        region_ids = {name: i for i, name in enumerate(known)}
    unknown = sorted(set(cell.regions) - set(region_ids))
    if unknown:
        raise ConfigError(f"Unknown cell.regions {unknown}; the regions are {sorted(region_ids)}")

    init_states: dict[int, np.ndarray] = {}
    parameters: dict[int, np.ndarray] = {}
    for name, rid in region_ids.items():
        overrides = {
            **cell.parameters,
            **(cell.regions[name].parameters if name in cell.regions else {}),
        }
        for p in overrides:
            _index(module, "parameter", p)  # raises ConfigError for unknown names
        params = module["init_parameter_values"](**overrides)
        states = module["init_state_values"]()
        if cell.steady_state is not None:
            label = _safe_name(name)
            states = _steady_state(cell, module, fun, states, params, label, cache_dir, comm)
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


@dataclass
class Regions:
    """Each node's region: ``markers`` holds a region's value at every ODE dof (``None`` for
    one region), and ``ids`` maps each region's name to its value."""

    markers: dolfinx.fem.Function | None
    ids: dict[str, int]


def _p1_values(name: str, field: "Field", V: dolfinx.fem.FunctionSpace) -> np.ndarray:
    """The field's values at every dof of the ODE space ``V`` (ghosts included)."""
    fs = field.function.function_space
    try:
        element = fs.element.basix_element
    # a quadrature (or mixed) element has no Basix element: RuntimeError as documented, but
    # dolfinx 0.12's binding raises ValueError
    except (RuntimeError, ValueError) as e:
        raise ConfigError(
            f"cell.layers: field {name!r} must be a scalar P1 field; it is not a Lagrange field "
            f"({e})",
        ) from e
    if element.discontinuous or element.degree != 1 or fs.dofmap.index_map_bs != 1:
        bs = fs.dofmap.index_map_bs
        shape = f"a vector (block size {bs})" if bs != 1 else "scalar"
        kind = "discontinuous" if element.discontinuous else "continuous"
        raise ConfigError(
            f"cell.layers: field {name!r} must be a scalar P1 field; it is {shape}, {kind}, of "
            f"degree {element.degree}",
        )
    g = dolfinx.fem.Function(V)
    g.interpolate(field.function)
    return np.array(g.x.array.real, dtype=float)


def _field_regions(name: str, field: "Field", V: dolfinx.fem.FunctionSpace) -> Regions:
    """The regions of a categorical field: its legend's names, in the order of their values."""
    legend = field.values
    if not legend:
        raise ConfigError(
            f"cell.layers: field {name!r} has no legend (`values`), which names the regions; "
            f"give it one in a [fields.{name}] table",
        )
    ordered = sorted(legend.items(), key=lambda item: (item[1], item[0]))
    values = np.array([v for _, v in ordered], dtype=float)
    if len(np.unique(values)) != len(values):
        raise ConfigError(f"cell.layers: field {name!r}'s legend {legend} repeats a value")
    x = _p1_values(name, field, V)
    markers = dolfinx.fem.Function(V)
    # The legend check (`lookup_field`) holds the values to their legend: take the nearest.
    markers.x.array[:] = np.argmin(np.abs(x[:, None] - values[None, :]), axis=1)
    return Regions(markers=markers, ids={n: i for i, (n, _) in enumerate(ordered)})


def _cell_tag_regions(geo: CLIGeometry, V: dolfinx.fem.FunctionSpace) -> Regions:
    """The regions of the geometry's cell tags, named after their markers."""
    tdim = geo.mesh.topology.dim
    tags = sorted((value, name) for name, (value, dim) in geo.markers.items() if dim == tdim)
    if geo.cfun is None or not tags:
        raise ConfigError("cell.layers.source = 'cell_tags' requires cell tags with markers")
    values = [value for value, _ in tags]
    shared = sorted({name for value, name in tags if values.count(value) > 1})
    if shared:
        raise ConfigError(
            f"cell.layers.source = 'cell_tags': the cell markers {shared} share a tag value, so "
            "their regions cannot be told apart",
        )
    local = set(np.unique(geo.cfun.values).tolist())
    unnamed = sorted(set().union(*geo.mesh.comm.allgather(local)) - set(values))
    if unnamed:
        raise ConfigError(
            f"cell.layers.source = 'cell_tags': the cell tags {unnamed} have no marker name, "
            "which names their region",
        )
    markers = dolfinx.fem.Function(V)
    markers.x.array[:] = -1
    geo.mesh.topology.create_connectivity(tdim, tdim)  # needed by locate_dofs_topological
    for rid, (value, _name) in enumerate(tags):
        dofs = dolfinx.fem.locate_dofs_topological(V, tdim, geo.cfun.find(value))
        markers.x.array[dofs] = rid
    # Collective: uncovered cells may live on some ranks only, and every rank must raise.
    uncovered = bool(np.any(markers.x.array < 0))
    if geo.mesh.comm.allreduce(uncovered, op=MPI.LOR):
        raise ConfigError("cell.layers.source = 'cell_tags': the cell tags do not cover every cell")
    return Regions(markers=markers, ids={name: i for i, (_, name) in enumerate(tags)})


def _transmural_regions(cell: CellConfig, geo: CLIGeometry, V) -> Regions:
    layers = cell.layers
    assert layers is not None and layers.source == "rule"
    if geo.ffun is None:
        raise ConfigError("cell.layers.rule = 'transmural' requires facet markers")
    endo = layers.endo_markers or default_endo_markers(geo)
    epi = get_marker(geo, layers.epi_marker)[0]
    ids = [get_marker(geo, m)[0] for m in endo]
    # region i is TRANSMURAL_REGIONS[i]: mid 0, endo 1, epi 2 (expand_layer's defaults)
    if len(ids) == 1:
        markers = expand_layer(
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
    elif len(ids) == 2:
        markers = expand_layer_biv(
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
    else:
        raise ConfigError("cell.layers.endo_markers must have 1 (LV) or 2 (LV, RV) entries")
    names = cell.region_names()
    assert names is not None
    return Regions(markers=markers, ids={n: i for i, n in enumerate(names)})


def _warn_empty(regions: Regions, comm: MPI.Comm) -> None:
    """Log a warning naming the regions no node is in (they are still paced)."""
    assert regions.markers is not None
    n = regions.markers.function_space.dofmap.index_map.size_local
    owned = regions.markers.x.array[:n]
    counts = np.array([np.count_nonzero(owned == i) for i in regions.ids.values()])
    counts = comm.allreduce(counts, op=MPI.SUM)
    empty = [name for name, count in zip(regions.ids, counts) if count == 0]
    if empty and comm.rank == 0:
        logger.warning(f"cell.layers: no node is in the region(s) {empty}")


def build_regions(
    cell: CellConfig,
    geo: CLIGeometry,
    V: dolfinx.fem.FunctionSpace,
    field: "Field | None" = None,
) -> Regions:
    """Each node of the ODE space ``V`` in its region, from ``[cell.layers]``.

    ``field`` is the field ``cell.layers.field`` names (``source = "field"`` only). Collective.
    A region no node is in is logged as a warning.
    """
    layers = cell.layers
    if layers is None:
        return Regions(markers=None, ids={"tissue": 0})
    if layers.source == "field":
        if field is None:
            raise ConfigError(f"cell.layers.field {layers.field!r}: pass the field")
        regions = _field_regions(layers.field, field, V)
    elif layers.source == "cell_tags":
        regions = _cell_tag_regions(geo, V)
    else:
        regions = _transmural_regions(cell, geo, V)
    _warn_empty(regions, geo.mesh.comm)
    return regions
