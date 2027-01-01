"""Where and when the sources of ``[activation]`` start, and the activation times computed
from them.

The first part gives the cells of a box, a point or a marker, the random endocardial points and
the times of a field. The second computes activation times: :func:`eikonal_times` at every vertex,
and :func:`durrer_activation` on the endocardium. The third keeps them in a file, that of
:func:`prepared_path`: :func:`ensure_prepared` computes them again when the sources, the geometry
or the method changed, and :func:`read_prepared` reads them on any number of ranks. The last finds
the cell model's own stimulus, and :func:`prescribed_parameters` sets it to fire at given times.
Everything here is collective but :func:`fingerprint`, :func:`needs_preparing`,
:func:`prepared_path`, :func:`cell_stimulus` and :func:`warn_of_cell_stimulus`.
"""

import gc
import hashlib
import json
import logging
import os
import uuid
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from mpi4py import MPI

import dolfinx
import h5py
import io4dolfinx
import numpy as np
import numpy.typing as npt
import pint
import ufl

from ..activation_sequence import BASE_MARKER_NAMES, EndocardialActivation, _vertex_to_dof
from ..eikonal import EikonalSolver
from ..eikonal import Source as EikonalSource
from ..units import ureg
from .cellmodel import CellModel
from .config import (
    GENERATED_GEOMETRY_TYPES,
    AnteriorPoint,
    BoxSource,
    CellConfig,
    Config,
    ConfigError,
    DurrerSource,
    EikonalVelocity,
    FieldSource,
    MarkerSource,
    PointSource,
    RandomEndocardialSource,
    Source,
    ms,
)
from .fields import lookup_field, p1_values
from .geometry import (
    CLIGeometry,
    build_fibers,
    build_sheets,
    cache_folder,
    default_endo_markers,
    get_marker,
    mesh_unit,
)
from .overrides import file_hash
from .sources import Recipe, naming, source_name

logger = logging.getLogger(__name__)

#: How far outside a box a vertex on its surface may lie, by round-off
_BOX_TOL = 1e-12

#: The function of ``activation.h5`` under the eikonal method: P1, ms, the eikonal solve plus
#: ``latency``, without ``activation.start``
ACTIVATION_TIME = "activation_time"
#: The attribute of ``activation.h5`` that says beat prepared it, and from what (JSON)
PREPARED_ATTRIBUTE = "beat_activation"
#: The version of that attribute and of how the times are computed. It is part of the fingerprint
PREPARED_FORMAT = 1
#: The folder (under the output folder) of the times of sources that are written in the config
PREPARED_FOLDER = "activation"
#: Round-off (ms) allowed in the comparisons of times
_TIME_TOL = 1e-9


def refuse_early(times: npt.ArrayLike, what: str | None, comm: MPI.Comm) -> None:
    """Refuse activation ``times`` (ms, with ``activation.start``) of which one is before t = 0:
    the run starts after it, so what it activates would miss that beat, without a word.

    ``what`` names the times in the error, such as ``"nodes"``; None is a source's one time.
    ``times`` are those this rank owns, so that each counts once; with times that every rank
    has, ``comm`` is ``MPI.COMM_SELF``. Those that are not finite do not count. Collective over
    ``comm``, all of whose ranks raise, or none.
    """
    values = np.atleast_1d(np.asarray(times).real)
    early = values[np.isfinite(values) & (values < -_TIME_TOL)]
    count = comm.allreduce(len(early), op=MPI.SUM)
    if not count:
        return
    first = comm.allreduce(float(early.min(initial=np.inf)), op=MPI.MIN)
    who, at = ("it", "at") if what is None else (f"{count} {what}", "the first at")
    raise ConfigError(
        f"{who} would fire before the run starts at t = 0, {at} {first:.6g} ms, and so miss that "
        "beat: set a larger activation.start",
    )


def _corners(mesh: dolfinx.mesh.Mesh) -> tuple[np.ndarray, np.ndarray]:
    """The smallest and the largest coordinates of the mesh, over all ranks."""
    x = mesh.geometry.x[:, : mesh.geometry.dim]
    low = np.min(mesh.comm.allgather(x.min(axis=0, initial=np.inf)), axis=0)
    high = np.max(mesh.comm.allgather(x.max(axis=0, initial=-np.inf)), axis=0)
    return low, high


def _mesh_extent(mesh: dolfinx.mesh.Mesh, unit: str) -> str:
    """Where the mesh is, for the error of a source that misses it."""
    corners = " to ".join(str([float(f"{a:.6g}") for a in corner]) for corner in _corners(mesh))
    return f"the coordinates are in the mesh unit, {unit}, and the mesh extends from {corners}"


def _check_dimension(key: str, coordinates: list[float], mesh: dolfinx.mesh.Mesh) -> None:
    gdim = mesh.geometry.dim
    if len(coordinates) != gdim:
        raise ConfigError(f"{key} needs {gdim} coordinates for a {gdim}D mesh")


def source_cells(
    source: BoxSource | PointSource,
    geo: CLIGeometry,
    unit: str,
) -> np.ndarray:
    """This rank's own cells of ``source``, sorted.

    A box has the cells wholly inside; a point those whose midpoint is within ``radius``, and
    always the one with the nearest midpoint. ``unit`` is the mesh's. A box that holds no cell
    and a point away from the mesh are refused: their coordinates are probably in another unit.
    """
    if isinstance(source, BoxSource):
        return _box_cells(source, geo.mesh, unit)
    return _point_cells(source, geo.mesh, unit)


def _box_cells(source: BoxSource, mesh: dolfinx.mesh.Mesh, unit: str) -> np.ndarray:
    gdim, tdim = mesh.geometry.dim, mesh.topology.dim
    _check_dimension("min and max", source.min, mesh)
    lo, hi = np.asarray(source.min), np.asarray(source.max)

    def inside(x: np.ndarray) -> np.ndarray:
        return np.all((x[:gdim].T >= lo - _BOX_TOL) & (x[:gdim].T <= hi + _BOX_TOL), axis=1)

    cells = dolfinx.mesh.locate_entities(mesh, tdim, inside)
    cells = np.sort(cells[cells < mesh.topology.index_map(tdim).size_local]).astype(np.int32)
    if mesh.comm.allreduce(len(cells), op=MPI.SUM) == 0:
        raise ConfigError(
            f"the box from {source.min} to {source.max} holds no cell of the mesh; "
            f"{_mesh_extent(mesh, unit)}",
        )
    return cells


def _point_cells(source: PointSource, mesh: dolfinx.mesh.Mesh, unit: str) -> np.ndarray:
    tdim = mesh.topology.dim
    _check_dimension("point", source.point, mesh)
    radius = float(source.radius.to(unit).magnitude)
    x = np.zeros(3)
    x[: len(source.point)] = source.point
    cells = np.arange(mesh.topology.index_map(tdim).size_local, dtype=np.int32)
    midpoints = dolfinx.mesh.compute_midpoints(mesh, tdim, cells)
    distance = np.linalg.norm(midpoints - x, axis=1)
    # The nearest cell of all ranks. A point as near to several cells (one on a vertex, say)
    # takes the one whose midpoint sorts first, whichever rank owns it.
    mine = None
    if len(cells):
        best = np.lexsort((*midpoints.T[::-1], distance))[0]
        diameter = mesh.h(tdim, cells[best : best + 1])[0]
        mine = (float(distance[best]), tuple(midpoints[best].tolist()), float(diameter))
    found = mesh.comm.allgather(mine)
    owner = min((f, rank) for rank, f in enumerate(found) if f is not None)[1]
    nearest, _, diameter = found[owner]
    if nearest > radius + diameter:
        raise ConfigError(
            f"the point {source.point} is outside the mesh, {nearest:.6g} {unit} from the "
            f"midpoint of the nearest cell; {_mesh_extent(mesh, unit)}",
        )
    selected = distance <= radius
    if mesh.comm.rank == owner:
        selected[best] = True
    return cells[selected]


def marker_tags(name: str, geo: CLIGeometry) -> tuple[dolfinx.mesh.MeshTags, int]:
    """The facet or cell tags that hold the marker ``name``, and its value there. A marker that
    tags nothing in the mesh is refused."""
    value, dim = get_marker(geo, name)
    tdim = geo.mesh.topology.dim
    tags = {tdim: geo.cfun, tdim - 1: geo.ffun}.get(dim)
    if tags is None:
        raise ConfigError(f"Marker {name!r} (dim {dim}) must be a facet or cell marker")
    if geo.mesh.comm.allreduce(len(tags.find(value)), op=MPI.SUM) == 0:
        raise ConfigError(
            f"Marker {name!r} tags no {'cell' if dim == tdim else 'facet'} of the mesh",
        )
    return tags, value


def marked_cells(name: str, geo: CLIGeometry) -> np.ndarray:
    """This rank's own cells of the cell marker ``name``."""
    tags, value = marker_tags(name, geo)
    cells = tags.find(value)
    return cells[cells < geo.mesh.topology.index_map(tags.dim).size_local]


@dataclass(slots=True)
class RandomPoints:
    """The points :func:`random_points` picked: the same on every rank, but for ``facets``."""

    points: np.ndarray  #: midpoints of the facets, one row of three coordinates each
    delays_ms: np.ndarray
    #: Each point's facet, or -1 on the ranks that do not own it
    facets: np.ndarray


def random_points(source: RandomEndocardialSource, geo: CLIGeometry) -> RandomPoints:
    """The midpoints of ``num_points`` random facets on the source's markers, with their delays.

    Picked on rank 0 from the seed, so every rank has the same. Another number of ranks lists
    the facets in another order, and so gives other points for the same seed. Warns if ``tol``
    makes every point select the whole mesh.
    """
    mesh = geo.mesh
    fdim = mesh.topology.dim - 1
    if geo.ffun is None:
        raise ConfigError("random endocardial points need facet markers")
    low, high = _corners(mesh)
    if np.all(high - low <= source.tol):
        logger.warning(
            "The random_endocardial source activates the whole mesh at once: its tol, "
            f"{source.tol:g}, is not smaller than the mesh, {np.max(high - low):.3g} across. "
            "tol is a number in the mesh's unit",
        )
    markers = source.markers or default_endo_markers(geo)
    facets = np.concatenate([geo.ffun.find(get_marker(geo, m)[0]) for m in markers])
    facets = facets[facets < mesh.topology.index_map(fdim).size_local].astype(np.int32)
    midpoints = mesh.comm.allgather(dolfinx.mesh.compute_midpoints(mesh, fdim, facets))
    all_midpoints = np.concatenate(midpoints)
    if len(all_midpoints) < source.num_points:
        raise ConfigError(
            f"only {len(all_midpoints)} facets on {markers}, fewer than "
            f"num_points = {source.num_points}",
        )
    picked = None
    if mesh.comm.rank == 0:
        rng = np.random.default_rng(source.seed)
        chosen = rng.choice(len(all_midpoints), size=source.num_points, replace=False)
        lo, hi = (ms(d) for d in source.delay_range)
        picked = (chosen, rng.uniform(lo, hi, source.num_points))
    chosen, delays = mesh.comm.bcast(picked, root=0)
    local = chosen - sum(len(m) for m in midpoints[: mesh.comm.rank])
    mine = (local >= 0) & (local < len(facets))
    own = np.full(source.num_points, -1, dtype=np.int32)
    own[mine] = facets[local[mine]]
    return RandomPoints(points=all_midpoints[chosen], delays_ms=delays, facets=own)


def _to_ms(name: str, unit: str | None) -> float:
    """What the values of the time field ``name`` are multiplied by to be in ms."""
    if not unit:
        logger.info("Field %r has no unit: its times are read as ms", name)
        return 1.0
    try:
        return float(ureg.Quantity(1.0, unit).to("ms").magnitude)
    except (pint.errors.PintError, ValueError) as e:
        raise ConfigError(f"field {name!r} has the unit {unit!r}, which is not a time: {e}") from e


def field_times(
    name: str,
    conf: Config,
    geo: CLIGeometry,
    comm: MPI.Intracomm,
) -> dolfinx.fem.Function:
    """The scalar P1 field ``name`` as times in ms (a new function; NaN and inf are kept)."""
    field = lookup_field(name, conf, geo, comm)
    V = dolfinx.fem.functionspace(geo.mesh, ("Lagrange", 1))
    times = dolfinx.fem.Function(V, name=name)
    times.x.array[:] = p1_values(name, field, V) * _to_ms(name, field.unit)
    return times


# --- activation times --------------------------------------------------------------------------


def _endocardium(geo: CLIGeometry, name: str) -> str:
    """The facet marker of the endocardium ``name`` (``LV_ENDO`` or ``RV_ENDO``), which older
    geometries call otherwise."""
    from cardiac_geometries.standard import OLD_FACET_NAMES

    names = [name, *(old for old, new in OLD_FACET_NAMES.items() if new == name)]
    return _facet_markers(geo, names)[0]


def _facet_markers(geo: CLIGeometry, names: Sequence[str]) -> list[str]:
    """Those of ``names`` that are facet markers of ``geo``; at least one must be."""
    fdim = geo.mesh.topology.dim - 1
    facets = [name for name, (_, dim) in geo.markers.items() if dim == fdim]
    found = [name for name in names if name in facets]
    if not found:
        raise ConfigError(
            f"it needs a facet marker {' or '.join(names)}; the geometry has {sorted(facets)}",
        )
    return found


def _myocardial_facet_tags(geo: CLIGeometry, endocardium: list[int]) -> dolfinx.mesh.MeshTags:
    """The facet tags without those facets tagged ``endocardium`` that belong to no cell of the
    myocardium, only to a valve region or a bath (by the names of the geometry standard). So the
    myocardium's facets on a meshed blood pool stay. A cell without a tag counts as myocardium.
    Whichever rank has a facet's cells, every rank that has the facet decides the same."""
    from cardiac_geometries.standard import NON_MYOCARDIUM

    assert geo.ffun is not None
    mesh, tags = geo.mesh, geo.ffun
    tdim = mesh.topology.dim
    outside = [
        value
        for name, (value, dim) in geo.markers.items()
        if dim == tdim and name in NON_MYOCARDIUM
    ]
    if geo.cfun is None or not outside:
        return tags
    mesh.topology.create_connectivity(tdim, tdim - 1)
    c_to_f = mesh.topology.connectivity(tdim, tdim - 1)
    # Each cell counts on the rank that owns it: the tags may leave out its ghosts elsewhere
    cells = np.arange(mesh.topology.index_map(tdim).size_local, dtype=np.int32)
    not_myocardium = geo.cfun.indices[np.isin(geo.cfun.values, outside)]
    touches = dolfinx.la.vector(mesh.topology.index_map(tdim - 1), 1, dtype=np.float64)
    touches.array[:] = 0.0
    for cell in np.setdiff1d(cells, not_myocardium):
        touches.array[c_to_f.links(cell)] = 1.0
    touches.scatter_reverse(dolfinx.la.InsertMode.add)
    touches.scatter_forward()
    keep = ~np.isin(tags.values, endocardium) | (touches.array[tags.indices] > 0)
    return dolfinx.mesh.meshtags(mesh, tdim - 1, tags.indices[keep], tags.values[keep])


def _anterior_point(source: DurrerSource, geo: CLIGeometry) -> np.ndarray:
    """The anterior point of ``source``: the one it gives, or the volume centroid of its region."""
    if isinstance(source.anterior, AnteriorPoint):
        return np.asarray(source.anterior.point)
    mesh, name = geo.mesh, source.anterior.region
    tdim = mesh.topology.dim
    regions = sorted(k for k, (_, dim) in geo.markers.items() if dim == tdim)
    if name not in regions or geo.cfun is None:
        raise ConfigError(
            f"anterior.region {name!r} is not a cell marker of the geometry: {regions}",
        )
    dx = ufl.Measure("dx", domain=mesh, subdomain_data=[(1, marked_cells(name, geo))])(1)
    x = ufl.SpatialCoordinate(mesh)

    def integral(integrand: Any) -> float:
        local = dolfinx.fem.assemble_scalar(dolfinx.fem.form(integrand * dx))
        return float(mesh.comm.allreduce(local.real, op=MPI.SUM))

    volume = integral(dolfinx.fem.Constant(mesh, dolfinx.default_scalar_type(1.0)))
    return np.array([integral(x[i]) for i in range(mesh.geometry.dim)]) / volume


def durrer_activation(source: DurrerSource, geo: CLIGeometry, unit: str) -> EndocardialActivation:
    """The endocardial activation of ``source``, without its ``time``. ``unit`` is the mesh's."""
    if geo.mesh.topology.dim != 3:
        raise ConfigError("it needs a 3-D mesh of both ventricles")
    lv, rv = _endocardium(geo, "LV_ENDO"), _endocardium(geo, "RV_ENDO")
    (epi,), base = _facet_markers(geo, ["EPI"]), _facet_markers(geo, BASE_MARKER_NAMES)
    values = {name: marker_tags(name, geo)[1] for name in (lv, rv, epi, *base)}
    assert geo.ffun is not None  # marker_tags
    facet_tags = geo.ffun
    if source.cells == "myocardium":
        facet_tags = _myocardial_facet_tags(geo, [values[lv], values[rv]])
        for name in (lv, rv):
            if geo.mesh.comm.allreduce(len(facet_tags.find(values[name])), op=MPI.SUM) == 0:
                raise ConfigError(
                    f"no facet of {name!r} belongs to the myocardium, only to valve regions or a "
                    'bath; set cells = "all" to start from them too',
                )
    try:
        return EndocardialActivation(
            geo.mesh,
            facet_tags,
            lv=values[lv],
            rv=values[rv],
            epi=values[epi],
            base=[values[name] for name in base],
            anterior_point=_anterior_point(source, geo),
            conduction_velocity=source.velocity,
            max_height=source.max_height,
            mesh_unit=unit,
        )
    except ConfigError:
        raise
    except ValueError as e:
        raise ConfigError(f"the endocardial activation cannot be computed: {e}") from e


def _seeds(V: dolfinx.fem.FunctionSpace, dofs: np.ndarray, times: Any) -> dolfinx.fem.Function:
    """The P1 function that is ``times`` at this rank's ``dofs`` (the smallest, where a dof comes
    more than once) and inf elsewhere, on every rank that has the dof, as its own or as a ghost."""
    imap = V.dofmap.index_map
    mine = (
        imap.local_to_global(np.asarray(dofs, dtype=np.int32)),
        np.broadcast_to(times, len(dofs)),
    )
    gathered = V.mesh.comm.allgather(mine)
    local = imap.global_to_local(np.concatenate([d for d, _ in gathered]))
    values = np.concatenate([t for _, t in gathered])
    seeds = dolfinx.fem.Function(V, name="seed_time")
    seeds.x.array[:] = np.inf
    np.minimum.at(seeds.x.array, local[local >= 0], values[local >= 0])
    return seeds


def _facet_dofs(V: dolfinx.fem.FunctionSpace, facets: np.ndarray) -> np.ndarray:
    """The P1 dofs of each of ``facets``, one row per facet."""
    topology = V.mesh.topology
    fdim = topology.dim - 1
    topology.create_connectivity(fdim, 0)
    f_to_v = topology.connectivity(fdim, 0)
    if len(facets) == 0:
        return np.zeros((0, 1), dtype=np.int32)
    return _vertex_to_dof(V)[np.array([f_to_v.links(f) for f in facets])]


def _delays_of_cells(points: RandomPoints, tol: float, geo: CLIGeometry) -> np.ndarray:
    """The delay (ms) of each of this rank's cells: the smallest of the points that its midpoint is
    within ``tol`` of along every axis, and inf without one. They are the cells that
    :func:`beat.stimulation.generate_random_activation` stimulates."""
    mesh = geo.mesh
    tdim = mesh.topology.dim
    owned = np.arange(mesh.topology.index_map(tdim).size_local, dtype=np.int32)
    midpoints = dolfinx.mesh.compute_midpoints(mesh, tdim, owned)
    delays = np.full(len(owned), np.inf)
    # one point at a time: all the pairs at once would not fit in memory where tol is large
    for x, delay in zip(points.points, points.delays_ms):
        near = np.all(np.abs(midpoints - x) <= tol, axis=1)
        delays[near] = np.minimum(delays[near], delay)
    return delays


def seed_times(source: Source, conf: Config, geo: CLIGeometry, unit: str) -> dolfinx.fem.Function:
    """Where and when an eikonal solve starts from ``source``: P1, in ms with the source's
    ``time``, and inf at the vertices that are not the source's.

    They are the vertices of the cells or facets the source selects (for ``random_endocardial``
    the cells within ``tol`` of a point, and the point's own facet), and for ``durrer`` those of
    the endocardium below ``max_height``. A vertex of several random points takes the smallest
    delay. ``unit`` is the mesh's.
    """
    assert not isinstance(source, FieldSource)  # check_recipe: the only source, without a solve
    time = ms(source.time)
    if isinstance(source, DurrerSource):
        seeds = durrer_activation(source, geo, unit).activation_times
        seeds.x.array[:] += time
        return seeds
    V = dolfinx.fem.functionspace(geo.mesh, ("Lagrange", 1))
    if isinstance(source, RandomEndocardialSource):
        chosen = random_points(source, geo)
        mine = np.flatnonzero(chosen.facets >= 0)
        facet_dofs = _facet_dofs(V, chosen.facets[mine])
        cell_delays = _delays_of_cells(chosen, source.tol, geo)
        cells = np.flatnonzero(np.isfinite(cell_delays))
        cell_dofs = V.dofmap.list[cells]
        dofs = np.concatenate([facet_dofs.ravel(), cell_dofs.ravel()])
        delays = np.concatenate(
            [
                np.repeat(chosen.delays_ms[mine], facet_dofs.shape[1]),
                np.repeat(cell_delays[cells], cell_dofs.shape[1]),
            ],
        )
        return _seeds(V, dofs, time + delays)
    if isinstance(source, MarkerSource):
        tags, value = marker_tags(source.marker, geo)
        if tags.dim < geo.mesh.topology.dim:
            return _seeds(V, _facet_dofs(V, tags.find(value)).ravel(), time)
        cells = marked_cells(source.marker, geo)
    else:
        cells = source_cells(source, geo, unit)
    return _seeds(V, V.dofmap.list[cells].ravel(), time)


def _directions(
    velocity: EikonalVelocity,
    conf: Config,
    geo: CLIGeometry,
) -> tuple[list[pint.Quantity], list[Any]]:
    """The velocities of the eikonal solve and their directions, one per dimension of the mesh."""
    mesh, fibers = geo.mesh, conf.geometry.fibers
    gdim = mesh.geometry.dim
    f0 = build_fibers(geo, fibers)
    if f0 is None:
        for key in ("sheet", "normal"):
            if getattr(velocity, key) is not None:
                raise ConfigError(
                    f"eikonal.velocity.{key} needs fibres, and geometry.fibers.type is 'isotropic'",
                )
        axes = np.eye(gdim, dtype=dolfinx.default_scalar_type)
        return [velocity.fibre] * gdim, [dolfinx.fem.Constant(mesh, e) for e in axes]
    if velocity.sheet is None:
        raise ConfigError(
            "eikonal.velocity.sheet is required with fibres (or set geometry.fibers.type = "
            "'isotropic' for one velocity in every direction)",
        )
    if gdim == 2:
        if velocity.normal is not None:
            raise ConfigError("eikonal.velocity.normal has no direction on a 2-D mesh: remove it")
        return [velocity.fibre, velocity.sheet], [f0, ufl.as_vector((-f0[1], f0[0]))]
    normal = velocity.sheet if velocity.normal is None else velocity.normal
    if (fibers.sheet if fibers.type == "axis" else geo.s0) is not None:
        s0, n0 = build_sheets(geo, fibers)
    elif normal != velocity.sheet:
        raise ConfigError(
            f"eikonal.velocity.normal ({normal}) differs from sheet ({velocity.sheet}), and the "
            "geometry has no sheets to tell them apart",
        )
    else:
        # any direction across the fibres: away from the axis they are the closest to
        ex, ey = (ufl.as_vector([float(i == k) for i in range(3)]) for k in (0, 1))
        along_x = ufl.gt(f0[0] ** 2, 0.5 * ufl.dot(f0, f0))
        s0, n0 = ufl.cross(f0, ufl.conditional(along_x, ey, ex)), None
    return [velocity.fibre, velocity.sheet, normal], [
        f0,
        s0,
        ufl.cross(f0, s0) if n0 is None else n0,
    ]


def eikonal_times(
    recipe: Recipe,
    conf: Config,
    geo: CLIGeometry,
    unit: str,
) -> dolfinx.fem.Function:
    """The activation time of every vertex (P1, ms): the first wave that reaches it.

    Each source has a solve of its own, and the times are the smallest of them, plus ``latency``;
    so a source whose tissue an earlier wave has already passed changes nothing there. Within a
    ``durrer`` or ``random_endocardial`` source the solve keeps the time of each of its vertices:
    a random point that the wave from another reaches before its own delay is late, by at most the
    width of ``delay_range``. ``activation.start`` is not included. ``unit`` is the mesh's.
    """
    mesh = geo.mesh
    if mesh.topology.dim < 2:
        raise ConfigError(
            f'activation.method = "eikonal": geometry.type = "{conf.geometry.type}" is a mesh of '
            "lines, and the eikonal equation is solved on a 2-D or 3-D mesh only",
        )
    assert recipe.eikonal is not None  # check_recipe
    velocities, directions = _directions(recipe.eikonal.velocity, conf, geo)
    try:
        solver = EikonalSolver(mesh, velocities, directions, mesh_unit=unit)
    except ValueError as e:
        raise ConfigError(f"the eikonal equation cannot be solved: {e}") from e
    times = dolfinx.fem.Function(solver.V, name=ACTIVATION_TIME)
    times.x.array[:] = np.inf
    for i, source in enumerate(recipe.source):
        with naming(source_name(i, source)):
            seeds = seed_times(source, conf, geo, unit)
            start = EikonalSource(lambda x: np.ones(x.shape[1], dtype=bool), t0=seeds)
            try:
                with warnings.catch_warnings():  # another source may reach what this one does not
                    warnings.filterwarnings("ignore", message=".*not reached by any source")
                    t = solver.solve([start], allow_unreached=True)
            except ValueError as e:
                raise ConfigError(f"the eikonal equation cannot be solved: {e}") from e
        times.x.array[:] = np.minimum(times.x.array, t.x.array)
    owned = times.x.array[: solver.V.dofmap.index_map.size_local]
    unreached = mesh.comm.allreduce(int(np.sum(~np.isfinite(owned))), op=MPI.SUM)
    if unreached:
        raise ConfigError(
            f"{unreached} vertices of the mesh have no activation time: no source reaches them",
        )
    times.x.array[:] += ms(recipe.eikonal.latency)
    return times


# --- activation.h5 -----------------------------------------------------------------------------


def endocardial_name(i: int) -> str:
    """The function of ``activation.h5`` for the recipe's ``i``-th source, a ``durrer`` one, under
    the stimulus method: DG0, the time (ms) each cell is stimulated with the source's ``time``,
    and inf in the other cells."""
    return f"endocardial_time_{i}"


@dataclass(frozen=True, slots=True)
class Prepared:
    """A file of activation times that :func:`ensure_prepared` found or made up to date."""

    path: Path
    #: The :func:`fingerprint` of the config it holds the times of
    fingerprint: str
    #: The sha256 of the times as the file holds them. Only the number of ranks they were computed
    #: on gives the same again: another picks other ``random_endocardial`` points, and orders and
    #: rounds the times differently
    times: str
    #: That number
    ranks: int


def needs_preparing(conf: Config, recipe: Recipe | None) -> bool:
    """Whether the method of ``conf`` uses times that are computed from the mesh: the eikonal
    ones (but for a ``field`` source, which gives them), or a ``durrer`` source's."""
    if conf.activation is None or recipe is None:
        return False
    if conf.activation.method == "eikonal":
        return any(not isinstance(source, FieldSource) for source in recipe.source)
    return any(isinstance(source, DurrerSource) for source in recipe.source)


def prepared_path(conf: Config, fingerprint: str) -> Path:
    """The file the times with this :func:`fingerprint` are kept in: beside ``activation.file``,
    under its name and the hash (``activation-<hash16>.h5``), or in the output folder for sources
    written in the config, ``activation/<hash16>.h5``. The hash in the name keeps apart the configs
    that share a recipe but not the geometry or ``activation.method``, and the runs of a sweep, as
    for the calibrated conductivities; configs that need the same times share the file.
    ``--overwrite`` leaves that folder alone."""
    assert conf.activation is not None
    if conf.activation.file is not None:
        recipe = conf.activation.file
        return recipe.with_name(f"{recipe.stem}-{fingerprint[:16]}.h5")
    return conf.output.folder / PREPARED_FOLDER / f"{fingerprint[:16]}.h5"


def _geometry_sha256(conf: Config) -> str:
    """The sha256 of the mesh and its tags: of the geometry file (with the fibres in it), with the
    metadata an older one keeps beside it, or of the ``[geometry]`` table of a mesh made in memory,
    without its fibres. The same on any number of ranks."""
    from cardiac_geometries.geometry import find_geometry_file

    geometry = conf.geometry
    if geometry.type == "file":
        path: Path | None = Path(geometry.path)
    elif geometry.type == "folder":
        path = find_geometry_file(geometry.folder)
    elif geometry.type in GENERATED_GEOMETRY_TYPES:
        path = find_geometry_file(cache_folder(geometry))
    else:
        table = geometry.model_dump(mode="json", exclude={"folder", "unit", "fibers"})
        return hashlib.sha256(json.dumps(table, sort_keys=True).encode()).hexdigest()
    if path is None:
        raise ConfigError(f"[geometry] type = {geometry.type!r}: its geometry file does not exist")
    files = sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]
    kinds = ("markers", "info", "microstructure", "additional_data")
    beside = [path.with_name(f"{kind}_{path.stem}.json") for kind in kinds]
    hashes = {str(p.relative_to(path.parent)): file_hash(p) for p in files}
    hashes |= {p.name: file_hash(p) for p in beside if p.is_file()}
    # by contents and not by name, so that a renamed file is the same geometry
    blob = json.dumps([hashes[name] for name in sorted(hashes)])
    return hashlib.sha256(blob.encode()).hexdigest()


def fingerprint(
    conf: Config,
    recipe: Recipe,
    geo_unit: str,
    geometry: str | None = None,
) -> str:
    """The sha256 of everything :func:`_compute` reads: the method, the geometry with its unit,
    and under eikonal all of the recipe and the fibres in use, under stimulus the ``durrer``
    sources with their places in the recipe. A ``field`` source is in neither: its times are not
    prepared. Read on this rank alone. ``geometry`` is :func:`_geometry_sha256` of ``conf``, if
    the caller has it already."""
    assert conf.activation is not None
    data: dict[str, Any] = {
        "format": PREPARED_FORMAT,
        "method": conf.activation.method,
        "geometry": geometry or _geometry_sha256(conf),
        "unit": str(ureg.Unit(geo_unit)),
    }
    if conf.activation.method == "eikonal":
        data["recipe"] = recipe.model_dump(mode="json")
        data["fibers"] = conf.geometry.fibers.model_dump(mode="json")
    else:
        data["durrer"] = {
            str(i): source.model_dump(mode="json")
            for i, source in enumerate(recipe.source)
            if isinstance(source, DurrerSource)
        }
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def _recorded(path: Path) -> dict[str, Any] | None:
    """What :data:`PREPARED_ATTRIBUTE` of ``path`` holds, read on this rank alone; None if there
    is no such file. A file without it is not beat's, and is refused."""
    if not path.exists():
        return None
    try:
        with h5py.File(path, "r") as f:
            return dict(json.loads(f.attrs[PREPARED_ATTRIBUTE]))
    except (OSError, KeyError, TypeError, ValueError) as e:
        raise ConfigError(
            f"{path} is not a file that beat prepared, and beat does not overwrite it: move it, or "
            "rename the activation.file that gives the prepared file its name",
        ) from e


def _broadcast(comm: MPI.Comm, fn: Callable[[], Any]) -> Any:
    """``fn()``, called on rank 0 alone, on every rank; its failure raises on every rank."""
    from .runner import _on_rank0  # it imports this module

    result: list[Any] = [None]

    def call() -> None:
        result[0] = fn()

    _on_rank0(comm, OSError, call)
    return comm.bcast(result[0], root=0)


def _compute(
    conf: Config,
    recipe: Recipe,
    geo: CLIGeometry,
    unit: str,
) -> dict[str, dolfinx.fem.Function]:
    """The functions of ``activation.h5``, by name."""
    assert conf.activation is not None
    if conf.activation.method == "eikonal":
        return {ACTIVATION_TIME: eikonal_times(recipe, conf, geo, unit)}
    functions = {}
    for i, source in enumerate(recipe.source):
        if isinstance(source, DurrerSource):
            with naming(source_name(i, source)):
                times = durrer_activation(source, geo, unit).cell_activation_times
            times.x.array[:] += ms(source.time)
            functions[endocardial_name(i)] = times
    return functions


def _values_sha256(file: h5py.File) -> str:
    """The sha256 of every dataset of ``file``, by name."""
    found: dict[str, bytes] = {}

    def visit(name: str, item: Any) -> None:
        if isinstance(item, h5py.Dataset):
            found[name] = np.asarray(item).tobytes()

    file.visititems(visit)
    digest = hashlib.sha256()
    for name in sorted(found):
        digest.update(name.encode() + b"\0" + hashlib.sha256(found[name]).digest())
    return digest.hexdigest()


def _write_prepared(
    path: Path,
    functions: dict[str, dolfinx.fem.Function],
    record: dict[str, Any],
    comm: MPI.Intracomm,
) -> str:
    """Write ``functions`` and the ``record`` into a temporary file, which then replaces ``path``:
    a write that fails leaves ``path`` as it was. Returns ``Prepared.times``, which is added to
    the record."""
    name = f".{path.stem}-{os.getpid()}-{uuid.uuid4().hex[:8]}.h5"
    tmp = path.with_name(comm.bcast(name, root=0))
    _broadcast(comm, lambda: path.parent.mkdir(parents=True, exist_ok=True))
    # Made here, and not by the first write, so that a folder that cannot be written to raises
    # on every rank.
    _broadcast(comm, lambda: h5py.File(tmp, "w").close())
    try:
        for name, function in functions.items():
            io4dolfinx.write_function(
                tmp,
                function,
                name=name,
                backend="h5py",
                on_input_mesh=True,  # else the values are read back in another order
            )

        def install() -> str:
            with h5py.File(tmp, "r+") as f:
                times = _values_sha256(f)
                f.attrs[PREPARED_ATTRIBUTE] = json.dumps({**record, "times": times})
            os.replace(tmp, path)
            return times

        return _broadcast(comm, install)
    except BaseException:
        # No collective here: the ranks may fail independently.
        if comm.rank == 0:
            tmp.unlink(missing_ok=True)
        raise


def _finite_range(functions: dict[str, dolfinx.fem.Function], comm: MPI.Intracomm) -> list[float]:
    """The first and the last finite time of ``functions``."""
    values = np.concatenate([f.x.array for f in functions.values()])
    values = values[np.isfinite(values)]
    first = comm.allreduce(float(values.min(initial=np.inf)), op=MPI.MIN)
    return [first, comm.allreduce(float(values.max(initial=-np.inf)), op=MPI.MAX)]


def ensure_prepared(
    conf: Config,
    recipe: Recipe | None,
    geo: CLIGeometry,
    comm: MPI.Intracomm,
    *,
    prepare: bool,
    restart: bool = False,
) -> Prepared | None:
    """Compute the times ``conf`` needs into :func:`prepared_path`, unless that file is up to date;
    None if it needs none.

    ``geo`` must be the geometry that ``conf.geometry`` describes: whether the file is up to date
    is decided from ``conf`` alone, so another mesh (refined or deformed, say) would go unseen.

    Without ``prepare``, and for a ``restart``, nothing is computed, and a missing or stale file is
    a :class:`ConfigError` that points at ``beat activation``. A file of that name which beat did
    not prepare is always refused. The times of a ``random_endocardial`` source are those of the run
    that prepared them: another number of ranks picks other points.
    """
    if not needs_preparing(conf, recipe):
        return None
    assert recipe is not None and conf.activation is not None
    recipe_file, unit = conf.activation.file, mesh_unit(conf, geo)

    def look() -> tuple[Path, dict[str, Any], Prepared | None]:
        from .. import __version__

        geometry = _geometry_sha256(conf)
        expected = fingerprint(conf, recipe, unit, geometry)
        record = {
            "format": PREPARED_FORMAT,
            "fingerprint": expected,
            "beat": __version__,
            "geometry": geometry,
            "ranks": comm.size,
        }
        if recipe_file is not None:
            record["recipe"] = file_hash(recipe_file)
        path = prepared_path(conf, expected)
        found = _recorded(path)
        if found is None or found.get("fingerprint") != expected or "times" not in found:
            return path, record, None
        return path, record, Prepared(path, expected, found["times"], found["ranks"])

    path, record, prepared = _broadcast(comm, look)
    if prepared is not None:
        logger.info(f"The activation times in {path} are up to date")
        return prepared
    if restart:
        raise ConfigError(
            f"Cannot restart: the activation times in {path} are missing or out of date. Put the "
            "original file back, or start the run again. `beat activation` computes them again, "
            "which gives the same times only on the number of ranks they were first computed on "
            "(activation_times in restart.json)",
        )
    if not prepare:
        raise ConfigError(
            f"The activation times in {path} are missing or out of date with the sources, the "
            "geometry or activation.method; this command computes none: run `beat activation`",
        )
    logger.info(f"Computing the activation times of {recipe_file or '[activation]'}")
    functions = _compute(conf, recipe, geo, unit)
    times = _write_prepared(path, functions, record, comm)
    first, last = _finite_range(functions, comm)
    logger.info(f"Wrote the activation times to {path}: from {first:.6g} ms to {last:.6g} ms")
    del functions
    gc.collect()  # collective destructors must fire together on every rank
    comm.barrier()
    return Prepared(path, record["fingerprint"], times, comm.size)


def _refuse_replaced(prepared: Prepared, comm: MPI.Comm) -> None:
    """Refuse a file that no longer has the fingerprint :func:`ensure_prepared` left it with."""

    def check() -> None:
        found = _recorded(prepared.path)
        # `times` too: the same config prepared on another number of ranks may give others
        if found is None or found.get("times") != prepared.times:
            raise ConfigError(
                f"{prepared.path} was replaced while this run was being set up, probably by "
                "another run that needs the same times and prepared them again (on another number "
                "of ranks, a random_endocardial source picks other points): start this run again",
            )

    _broadcast(comm, check)


def read_prepared(
    prepared: Prepared,
    geo: CLIGeometry,
    names: list[str],
) -> dict[str, dolfinx.fem.Function]:
    """The functions ``names`` of the ``prepared`` file, on ``geo``'s mesh. Refused if the file
    was replaced since :func:`ensure_prepared` returned it."""
    from cardiac_geometries.convert import read_field

    path, comm = prepared.path, geo.mesh.comm
    _refuse_replaced(prepared, comm)
    functions = {}
    for name in names:
        element = "P_1" if name == ACTIVATION_TIME else "DG_0"
        try:
            functions[name] = read_field(path, geo.mesh, name, name, element)
        except ValueError as e:
            raise ConfigError(f"{path}: {e}; run `beat activation` to prepare it again") from e
        functions[name].x.scatter_forward()
    _refuse_replaced(prepared, comm)  # nor while it was read
    return functions


def _count_nodes(where: np.ndarray, V: dolfinx.fem.FunctionSpace, comm: MPI.Intracomm) -> int:
    """How many nodes of the P1 space ``V`` ``where`` (one bool per local dof) is true at."""
    return comm.allreduce(int(np.sum(where[: V.dofmap.index_map.size_local])), op=MPI.SUM)


def _finite_field_times(
    name: str,
    conf: Config,
    geo: CLIGeometry,
    comm: MPI.Intracomm,
) -> dolfinx.fem.Function:
    """:func:`field_times`, refused unless every node has a finite time."""
    assert conf.activation is not None
    times = field_times(name, conf, geo, comm)
    missing = _count_nodes(~np.isfinite(times.x.array), times.function_space, comm)
    if missing:
        raise ConfigError(
            f"field {name!r} has no finite time at {missing} nodes, and "
            f'activation.method = "{conf.activation.method}" needs one at every node',
        )
    return times


def activation_times(
    conf: Config,
    recipe: Recipe,
    geo: CLIGeometry,
    comm: MPI.Intracomm,
    prepared: Prepared | None,
) -> dolfinx.fem.Function:
    """When each node is activated under the eikonal method (P1, ms), without
    ``activation.start``: the times in ``prepared``, or those of a lone ``field`` source, which
    must be finite everywhere."""
    source = recipe.source[0]
    if not isinstance(source, FieldSource):
        assert prepared is not None  # ensure_prepared
        return read_prepared(prepared, geo, [ACTIVATION_TIME])[ACTIVATION_TIME]
    with naming(source_name(0, source)):
        times = _finite_field_times(source.field, conf, geo, comm)
    times.x.array[:] += ms(source.time)
    return times


# --- the cells' own stimulus -------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CellStimulus:
    """The names of the parameters of a cell model's own stimulus."""

    start: str
    period: str
    duration: str
    amplitude: str
    #: Whether the stimulus is on at ``start`` of every period counted from t = 0, so that a start
    #: after the period never comes; otherwise the periods are counted from ``start``
    wraps: bool


#: ToR-ORd's and ten Tusscher's
_CELL_STIMULI = (
    CellStimulus(
        "i_Stim_Start",
        "i_Stim_Period",
        "i_Stim_PulseDuration",
        "i_Stim_Amplitude",
        wraps=False,
    ),
    CellStimulus("stim_start", "stim_period", "stim_duration", "stim_amplitude", wraps=True),
)


def cell_stimulus(names: Iterable[str]) -> CellStimulus | None:
    """The stimulus of a cell model with the parameters ``names``; None if it has none that is
    known."""
    names = set(names)
    for known in _CELL_STIMULI:
        if {known.start, known.period, known.duration, known.amplitude} <= names:
            return known
    return None


def _parameter_key(conf: CellConfig, region: str, name: str) -> str:
    """The config key that sets the parameter ``name`` in ``region``."""
    if region in conf.regions and name in conf.regions[region].parameters:
        return f"cell.regions.{region}.parameters.{name}"
    return f"cell.parameters.{name}"


def warn_of_cell_stimulus(cell: CellModel, conf: CellConfig) -> None:
    """Warn if the cells' own stimulus is on beside the sources of ``[activation]``."""
    index = cell.module["parameter"]
    stimulus = cell_stimulus(index)
    if stimulus is None:
        return
    amplitude = index[stimulus.amplitude]
    regions = [name for name, i in cell.region_ids.items() if cell.parameters[i][amplitude] != 0]
    if not regions:
        return
    where = "" if len(cell.region_ids) == 1 else f" (in the regions {', '.join(regions)})"
    keys = dict.fromkeys(_parameter_key(conf, name, stimulus.amplitude) for name in regions)
    logger.warning(
        f"The cell model's own stimulus is on{where}: its cells all fire at once, which hides "
        f"the activation of [activation]. Set {' and '.join(f'{key} = 0' for key in keys)}",
    )


#: The period (ms) of a cell stimulus that is to fire once
NEVER_AGAIN = 1e9


def _stimulus_parameter(key: str, given: str | None, found: str | None, cell: CellModel) -> str:
    """The cell parameter that ``activation.<key>`` names, else the one ``found`` by name."""
    if given is not None:
        if given not in cell.module["parameter"]:
            raise ConfigError(f"activation.{key}: the cell model has no parameter {given!r}")
        return given
    if found is None:
        raise ConfigError(
            f"activation.{key} is required: the cell model has no stimulus parameters by the "
            "names beat knows (i_Stim_Start or stim_start, and those beside it)",
        )
    return found


def _stimulus_durations(
    cell: CellModel,
    stimulus: CellStimulus,
    markers: dolfinx.fem.Function | None,
    num_dofs: int,
) -> np.ndarray:
    """How long (ms) the cells' own stimulus is on at every dof, in the region ``markers`` puts it
    in; without them, the longest of the regions."""
    index = cell.module["parameter"][stimulus.duration]
    durations = {i: float(parameters[index]) for i, parameters in cell.parameters.items()}
    out = np.full(num_dofs, max(durations.values()))
    if markers is not None:
        for i, duration in durations.items():
            out[markers.x.array == i] = duration
    return out


def prescribed_parameters(
    conf: Config,
    geo: CLIGeometry,
    cell: CellModel,
    comm: MPI.Intracomm,
    markers: dolfinx.fem.Function | None = None,
) -> dict[str, np.ndarray | float]:
    """The cell parameters that make each node's own stimulus fire at its time in
    ``activation.times``, after ``activation.start``, and again every ``activation.period``.

    By name: the stimulus's start (ms), one value per dof of the P1 space, ghosts included, and
    its period, :data:`NEVER_AGAIN` without ``activation.period``. Refused if a node would not
    fire: one without a finite time or with one before t = 0, one in a region whose stimulus is
    off, or one whose stimulus the end of the period would cut, if the model's stimulus wraps; or
    if its stimulus would never go off, because it lasts for the whole ``activation.period``.
    ``markers`` holds each node's region; without it every region of ``cell`` counts as having
    nodes.
    """
    activation = conf.activation
    assert activation is not None and activation.times is not None  # ActivationConfig
    known = cell_stimulus(cell.module["parameter"])
    start = _stimulus_parameter(
        "start_parameter",
        activation.start_parameter,
        known.start if known else None,
        cell,
    )
    # The period found by name belongs to the stimulus found by name: not to another one that
    # activation.start_parameter names, whose period would then be left as it is.
    found_period = known.period if known is not None and start == known.start else None
    unnamed = activation.period_parameter is None and found_period is None
    if activation.period is not None and unnamed and known is not None:
        raise ConfigError(
            f"activation.period_parameter is required: activation.start_parameter names {start!r}, "
            f"and not the stimulus beat knows ({known.start}), so beat does not know which "
            "parameter is its period",
        )
    out: dict[str, np.ndarray | float] = {}
    if activation.period is not None or activation.period_parameter is not None or found_period:
        period = _stimulus_parameter(
            "period_parameter",
            activation.period_parameter,
            found_period,
            cell,
        )
        out[period] = NEVER_AGAIN if activation.period is None else ms(activation.period)
    else:
        logger.warning(
            f"The cell model fires again after its own period, if its stimulus ({start}) has one: "
            "name that parameter in activation.period_parameter to fire once, or set "
            "activation.period too to choose it",
        )

    if known is not None and start == known.start:
        amplitude = cell.module["parameter"][known.amplitude]
        for name, i in cell.region_ids.items():
            if cell.parameters[i][amplitude] != 0:
                continue
            if markers is None or _count_nodes(markers.x.array == i, markers.function_space, comm):
                raise ConfigError(
                    f"the cell model's own stimulus is off in the region {name!r}, and "
                    'activation.method = "prescribed" fires the cells with it: remove '
                    f"{_parameter_key(conf.cell, name, known.amplitude)} = 0",
                )

    with naming("activation.times"):
        times = _finite_field_times(activation.times, conf, geo, comm)
    V = times.function_space
    fires = ms(activation.start) + times.x.array.real
    with naming("activation.times"):
        refuse_early(fires[: V.dofmap.index_map.size_local], "nodes", comm)
    if activation.period is not None and known is not None and start == known.start:
        durations = _stimulus_durations(cell, known, markers, len(fires))
        owned = durations[: V.dofmap.index_map.size_local]
        longest = comm.allreduce(float(owned.max(initial=0.0)), op=MPI.MAX)
        if ms(activation.period) <= longest:
            raise ConfigError(
                f"activation.period ({activation.period}) must be longer than the cell model's own "
                f"stimulus ({known.duration} = {longest:.6g} ms), which would never go off",
            )
        latest = ms(activation.period) - durations
        cut = fires > latest + _TIME_TOL
        late = _count_nodes(cut, V, comm) if known.wraps else 0
        if late:
            last = comm.allreduce(float(latest[cut].min(initial=np.inf)), op=MPI.MIN)
            raise ConfigError(
                f"activation.times: at {late} nodes the end of the period would cut the stimulus, "
                "which may then not fire them: this cell model counts its start from the start of "
                f"each period. activation.start plus the time must be at most {last:.6g} ms; or "
                f"set a longer activation.period ({activation.period})",
            )
    out[start] = fires
    return out
