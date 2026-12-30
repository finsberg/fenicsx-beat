"""Where and when the sources of ``activation.toml`` start: the cells of a box or a point, the
random endocardial points and the times a field gives. Everything here is collective."""

import logging
from dataclasses import dataclass

from mpi4py import MPI

import dolfinx
import numpy as np
import pint

from ..units import ureg
from .config import Config, ConfigError, ms
from .fields import lookup_field, p1_values
from .geometry import CLIGeometry, default_endo_markers, get_marker
from .sources import BoxSource, PointSource, RandomEndocardialSource

logger = logging.getLogger(__name__)

#: How far outside a box a vertex on its surface may lie, by round-off
_BOX_TOL = 1e-12


def _mesh_extent(mesh: dolfinx.mesh.Mesh, unit: str) -> str:
    """Where the mesh is, for the error of a source that misses it."""
    x = mesh.geometry.x[:, : mesh.geometry.dim]
    lo = np.min(mesh.comm.allgather(x.min(axis=0, initial=np.inf)), axis=0)
    hi = np.max(mesh.comm.allgather(x.max(axis=0, initial=-np.inf)), axis=0)
    corners = " to ".join(str([float(f"{a:.6g}") for a in corner]) for corner in (lo, hi))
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
    the facets in another order, and so gives other points for the same seed.
    """
    mesh = geo.mesh
    fdim = mesh.topology.dim - 1
    if geo.ffun is None:
        raise ConfigError("random endocardial points need facet markers")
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
