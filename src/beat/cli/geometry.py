"""Build meshes, markers, fibers and the conductivity tensor from ``[geometry]``/``[ep]``."""

import gc
import hashlib
import json
import logging
import os
import shutil
import uuid
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mpi4py import MPI

import dolfinx
import numpy as np

from .. import geometry as beat_geometry
from ..conductivities import (
    define_conductivity_tensor,
    get_harmonic_mean_conductivity,
    is_orthotropic,
)
from ..units import ureg
from .config import (
    GENERATED_GEOMETRY_TYPES,
    ConfigError,
    EPConfig,
    FibersConfig,
    FileGeometry,
    GeometryConfig,
)

logger = logging.getLogger(__name__)

META_FILE = "beat_geometry.json"


@dataclass
class CLIGeometry:
    mesh: dolfinx.mesh.Mesh
    ffun: dolfinx.mesh.MeshTags | None = None
    cfun: dolfinx.mesh.MeshTags | None = None
    markers: dict[str, tuple[int, int]] = field(default_factory=dict)
    f0: Any = None
    s0: Any = None
    n0: Any = None
    unit: str | None = None  # the mesh's length unit; unset: the config's `geometry.unit`
    info: dict[str, Any] = field(default_factory=dict)
    additional_data: dict[str, Any] = field(default_factory=dict)
    additional_data_info: dict[str, dict[str, Any]] = field(default_factory=dict)
    electrodes: dict[str, list[float]] = field(default_factory=dict)


def mesh_unit(conf: Any, geo: CLIGeometry) -> str:
    """The length unit of ``geo``'s mesh: the geometry's own (a file's), else ``[geometry] unit``.

    ``conf`` is the whole :class:`Config`. Every consumer of the mesh unit (stimulus and
    conductivity scaling, the ECG electrodes) reads it through here.
    """
    unit = geo.unit or conf.geometry.unit
    if unit is None:
        raise ConfigError(
            "the geometry has no length unit: a geometry file carries its own, so an injected "
            "CLIGeometry must carry its unit (or [geometry] must set one)",
        )
    return unit


def get_marker(geo: CLIGeometry, name: str) -> tuple[int, int]:
    if name not in geo.markers:
        raise ConfigError(f"Marker {name!r} not found in geometry markers {sorted(geo.markers)}")
    return geo.markers[name]


def default_endo_markers(geo: CLIGeometry) -> list[str]:
    """Endocardial facet markers of a cardiac-geometriesx geometry.

    ``ENDO`` (slab, LV ellipsoid), ``LV_ENDO``/``RV_ENDO`` (UKB, ukb-atlas >= 2.0), else
    ``LV``/``RV`` (BiV ellipsoid).
    """
    if "ENDO" in geo.markers:
        return ["ENDO"]
    if "LV_ENDO" in geo.markers:
        return [m for m in ("LV_ENDO", "RV_ENDO") if m in geo.markers]
    return ["LV", "RV"]


def _axis_facet_tags(
    mesh: dolfinx.mesh.Mesh,
    lengths: list[float],
) -> tuple[dolfinx.mesh.MeshTags, dict[str, tuple[int, int]]]:
    """Tag the faces x_i = 0 / x_i = L_i as X0/X1, Y0/Y1, Z0/Z1 (values 1..6)."""
    fdim = mesh.topology.dim - 1
    names: dict[str, tuple[int, int]] = {}
    entities = []
    values = []
    for axis, (letter, length) in enumerate(zip("XYZ", lengths)):
        for side, coord in ((0, 0.0), (1, length)):
            value = 2 * axis + side + 1
            facets = dolfinx.mesh.locate_entities_boundary(
                mesh,
                fdim,
                lambda x, a=axis, c=coord: np.isclose(x[a], c),
            )
            names[f"{letter}{side}"] = (value, fdim)
            entities.append(facets)
            values.append(np.full(len(facets), value, dtype=np.int32))
    ent = np.concatenate(entities).astype(np.int32)
    val = np.concatenate(values)
    order = np.argsort(ent)
    ffun = dolfinx.mesh.meshtags(mesh, fdim, ent[order], val[order])
    return ffun, names


def _geometry_hash(conf: GeometryConfig) -> str:
    # `unit` doesn't affect the generated mesh (only how the CLI later interprets its
    # coordinates), so excluding it avoids needless regeneration; `folder` is the cache
    # location itself and would make the hash location-dependent; `fibers` stays IN the hash
    # since it drives `create_fibers` below.
    blob = json.dumps(conf.model_dump(mode="json", exclude={"folder", "unit"}), sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def _needs_regeneration(meta: Path, current_hash: str) -> tuple[bool, str | None]:
    """Whether the cached geometry at ``meta`` is stale.

    Called on rank 0 only, before the result is broadcast to the other ranks: must never raise,
    or the other ranks would deadlock waiting on the broadcast. A missing, unreadable or corrupt
    metadata file (e.g. left behind by a job killed mid-write) just means "regenerate".
    """
    if not meta.is_file():
        return True, None
    try:
        cached_hash = json.loads(meta.read_text()).get("hash")
    except (OSError, ValueError, AttributeError) as e:
        # ValueError also catches json.JSONDecodeError and UnicodeDecodeError.
        return True, f"Ignoring unreadable/corrupt {meta} ({e}); regenerating geometry"
    return cached_hash != current_hash, None


def cache_folder(conf: GeometryConfig) -> Path:
    """The folder a generated geometry is cached in: ``geometry.folder/<hash16>/``.

    Keyed by the geometry hash so that different geometry parameters (e.g. an array-job sweep
    over ``geometry.dx``) never share, overwrite or delete each other's mesh, and so that
    ``geometry.folder`` itself -- possibly the config's own directory -- is never deleted.
    """
    return Path(conf.folder) / _geometry_hash(conf)[:16]


def _install_generated(tmp: Path, target: Path, geometry_type: str, h: str) -> None:
    """Move the freshly generated ``tmp`` folder into place as ``target`` (rank 0 only).

    ``target`` is a hash-keyed subfolder beat itself owns, so a stale/corrupt one may be
    replaced. If a concurrent job already installed a complete entry for the same hash, it is
    reused and ``tmp`` discarded. The metadata file is written into ``tmp`` *before* the
    (atomic) rename, so ``target`` only ever appears complete.
    """
    (tmp / META_FILE).write_text(json.dumps({"type": geometry_type, "hash": h}, indent=2))
    for _ in range(3):
        if not _needs_regeneration(target / META_FILE, h)[0]:
            shutil.rmtree(tmp, ignore_errors=True)  # another job finished first: reuse its
            return
        if target.exists():
            # Stale or partial entry beat created: move it aside first (atomic), then delete.
            trash = target.with_name(f".trash-{target.name}-{os.getpid()}-{uuid.uuid4().hex[:8]}")
            try:
                os.rename(target, trash)
            except FileNotFoundError:
                pass  # another job removed/replaced it meanwhile; re-check
            else:
                shutil.rmtree(trash, ignore_errors=True)
        try:
            os.rename(tmp, target)
            return
        except OSError:
            continue  # another job installed ``target`` in between; re-check
    raise OSError(f"Could not install the generated geometry into {target}")


def ensure_generated(conf: GeometryConfig, comm: MPI.Intracomm) -> Path:
    """Generate a cardiac-geometriesx mesh into :func:`cache_folder` unless it is up to date.

    Generation writes into a private temporary sibling folder, which is then atomically
    renamed into place, so concurrent jobs generating the same geometry never see (or delete)
    each other's half-written mesh. Nothing else in ``geometry.folder`` is ever touched.
    """
    import cardiac_geometries as cg

    from .runner import _on_rank0

    h = _geometry_hash(conf)
    target = cache_folder(conf)
    meta = target / META_FILE
    need = True
    if comm.rank == 0:
        need, warning = _needs_regeneration(meta, h)
        if warning:
            logger.warning(warning)
    need = comm.bcast(need, root=0)
    if not need:
        logger.info(f"Reusing cached {conf.type} geometry in {target}")
        return target

    logger.info(f"Generating {conf.type} geometry in {target}")
    name = f".tmp-{target.name}-{os.getpid()}-{uuid.uuid4().hex[:8]}" if comm.rank == 0 else None
    tmp: Path = target.with_name(comm.bcast(name, root=0))
    _on_rank0(comm, OSError, lambda: target.parent.mkdir(parents=True, exist_ok=True))
    generator = getattr(cg.mesh, conf.type)
    kwargs = conf.generator_kwargs()
    kwargs["create_fibers"] = conf.fibers.type == "from_geometry"
    try:
        generator(outdir=tmp, comm=comm, **kwargs)
    except BaseException as e:
        # No collective here (ranks may fail independently): best-effort cleanup only.
        if comm.rank == 0:
            shutil.rmtree(tmp, ignore_errors=True)
        if isinstance(e, ImportError):
            # e.g. BiV/UKB fibers need fenicsx-ldrb; every rank hits the same import.
            raise ConfigError(
                f"Generating a {conf.type!r} geometry needs an optional package: {e}",
            ) from e
        raise
    _on_rank0(comm, OSError, lambda: _install_generated(tmp, target, conf.type, h))
    return target


def _from_folder(folder: Path, comm: MPI.Intracomm) -> CLIGeometry:
    import cardiac_geometries as cg

    if not Path(folder).is_dir():
        raise ConfigError(f"Geometry folder {folder} does not exist")
    # geometry.h5, or geometry.bp (cardiac-geometriesx < 0.24 wrote that by default)
    path = cg.geometry.find_geometry_file(folder)
    if path is None:
        raise ConfigError(f"Geometry folder {folder} holds no geometry.h5 or geometry.bp")
    g = cg.geometry.Geometry.from_file(comm=comm, path=path)
    return _geometry_of(g, None)


def _geometry_of(g: Any, unit: str | None) -> CLIGeometry:
    """The :class:`CLIGeometry` of a cardiac-geometriesx ``Geometry`` read from a file."""
    return CLIGeometry(
        mesh=g.mesh,
        ffun=g.ffun,
        cfun=g.cfun,
        markers=dict(g.markers or {}),
        f0=g.f0,
        s0=g.s0,
        n0=g.n0,
        unit=unit,
        info=dict(g.info or {}),
        additional_data=dict(g.additional_data or {}),
        additional_data_info=dict(g.additional_data_info or {}),
        electrodes=dict(g.electrodes or {}),
    )


def _prepare_file(conf: FileGeometry, comm: MPI.Intracomm, prepare: bool) -> Path:
    """The geometry file of ``conf``, built from its recipe first when that is stale.

    Collective: every rank takes the same branch. Without ``prepare`` nothing is built, and a
    missing or stale file is a :class:`ConfigError` that points at ``beat geometry``.
    """
    import cardiac_geometries as cg
    from cardiac_geometries import recipe

    path = Path(conf.path)
    if conf.recipe is None:
        if not comm.bcast(path.is_file() if comm.rank == 0 else None, root=0):
            raise ConfigError(
                f"Geometry file {path} does not exist, and [geometry] sets no recipe to build it "
                "from: make the file, or set `recipe` and run `beat geometry`",
            )
        return path
    try:
        current = recipe.up_to_date(conf.recipe, path, comm)
    except (ValueError, FileNotFoundError) as e:
        raise ConfigError(f"geometry.recipe {conf.recipe}: {e}") from e
    if current:
        logger.info(f"Reusing {path}, built from {conf.recipe}")
        return path
    if not prepare:
        raise ConfigError(
            f"Geometry file {path} is missing or out of date with its recipe {conf.recipe}"
            "; this command builds nothing: run `beat geometry` to build it",
        )
    logger.info(f"Building {path} from {conf.recipe}")
    try:
        cg.build(conf.recipe, path, comm)
    except (ValueError, FileNotFoundError) as e:
        raise ConfigError(f"geometry.recipe {conf.recipe}: {e}") from e
    gc.collect()  # collective destructors must fire together on every rank
    comm.barrier()
    return path


def _from_file(conf: FileGeometry, comm: MPI.Intracomm, prepare: bool) -> CLIGeometry:
    import cardiac_geometries as cg

    path = _prepare_file(conf, comm, prepare)
    try:
        g = cg.geometry.Geometry.from_file(comm=comm, path=path)
    except Exception as e:
        raise ConfigError(
            f"Geometry file {path} cannot be read as a geometry ({e!r}): make the file, or set "
            "`recipe` and run `beat geometry`",
        ) from e
    unit = g.unit
    if unit is None:
        if conf.unit is None:
            raise ConfigError(f"Geometry file {path} records no length unit: set geometry.unit")
        unit = conf.unit
    elif conf.unit is not None and ureg.Unit(conf.unit) != ureg.Unit(unit):  # not spellings
        warnings.warn(
            f"geometry.unit = {conf.unit!r} differs from the unit {unit!r} that {path} records; "
            f"using {unit!r}",
            UserWarning,
            stacklevel=3,
        )
    return _geometry_of(g, unit)


def build_geometry(
    conf: GeometryConfig,
    comm: MPI.Intracomm = MPI.COMM_WORLD,
    *,
    prepare: bool = True,
) -> CLIGeometry:
    """The mesh, markers and fibers of ``[geometry]``.

    ``prepare`` lets a ``type = "file"`` with a recipe build its file when that is missing or
    stale; without it such a file is a :class:`ConfigError` and nothing is built. The other
    types build their own cache regardless, as they always did.
    """
    if conf.type == "file":
        return _from_file(conf, comm, prepare)
    if conf.type == "folder":
        return _from_folder(conf.folder, comm)
    if conf.type in GENERATED_GEOMETRY_TYPES:
        return _from_folder(ensure_generated(conf, comm), comm)
    if conf.type == "interval":
        n = max(1, round(conf.length / conf.dx))
        mesh = dolfinx.mesh.create_interval(comm, n, [0.0, conf.length])
        ffun, markers = _axis_facet_tags(mesh, [conf.length])
        return CLIGeometry(mesh=mesh, ffun=ffun, markers=markers)
    if conf.type == "rectangle":
        n_xy = [max(1, round(conf.lx / conf.dx)), max(1, round(conf.ly / conf.dx))]
        mesh = dolfinx.mesh.create_rectangle(comm, [[0.0, 0.0], [conf.lx, conf.ly]], n_xy)
        ffun, markers = _axis_facet_tags(mesh, [conf.lx, conf.ly])
        return CLIGeometry(mesh=mesh, ffun=ffun, markers=markers)
    if conf.type == "box_slab":
        g = beat_geometry.get_3D_slab_geometry(comm, conf.dx, conf.lx, conf.ly, conf.lz)
        ffun, markers = _axis_facet_tags(g.mesh, [conf.lx, conf.ly, conf.lz])
        return CLIGeometry(mesh=g.mesh, ffun=ffun, markers=markers, f0=g.f0, s0=g.s0, n0=g.n0)
    raise ConfigError(f"Unsupported geometry type {conf.type!r}")  # pragma: no cover


def build_fibers(geo: CLIGeometry, fibers: FibersConfig) -> Any:
    if fibers.type == "isotropic":
        return None
    if fibers.type == "from_geometry":
        if geo.f0 is None:
            raise ConfigError(
                "geometry.fibers.type = 'from_geometry' but the geometry has no fiber field; "
                "use type = 'axis' or 'isotropic', or a mesh with fibers",
            )
        return geo.f0
    gdim = geo.mesh.geometry.dim
    axis = "xyz".index(fibers.direction)
    if axis >= gdim:
        raise ConfigError(f"Fiber direction {fibers.direction!r} not valid for a {gdim}D mesh")
    vec = np.zeros(gdim, dtype=dolfinx.default_scalar_type)
    vec[axis] = 1.0
    return dolfinx.fem.Constant(geo.mesh, vec)


def build_sheets(geo: CLIGeometry, fibers: FibersConfig) -> tuple[Any, Any]:
    """The sheet direction and the sheet normal (or None: the fibers cross the sheets) of
    orthotropic conductivities: the geometry's ``s0`` and ``n0`` for ``from_geometry`` fibers,
    the ``sheet`` axis (and no normal) for ``axis`` fibers."""
    if fibers.type == "isotropic":
        raise ConfigError(
            "orthotropic conductivities (sigma_in/sigma_en or calibrate.normal) need fibers; "
            "geometry.fibers.type is 'isotropic'",
        )
    if fibers.type == "from_geometry":
        if geo.s0 is None:
            raise ConfigError(
                "orthotropic conductivities need sheets, and the geometry has no sheet field "
                "(s0); use type = 'axis' with a sheet, or a mesh with sheets",
            )
        return geo.s0, geo.n0
    if fibers.sheet is None:
        raise ConfigError(
            "orthotropic conductivities need geometry.fibers.sheet, the sheet axis, for axis "
            "fibers",
        )
    gdim = geo.mesh.geometry.dim
    axis = "xyz".index(fibers.sheet)
    if axis >= gdim:
        raise ConfigError(f"Sheet direction {fibers.sheet!r} not valid for a {gdim}D mesh")
    vec = np.zeros(gdim, dtype=dolfinx.default_scalar_type)
    vec[axis] = 1.0
    return dolfinx.fem.Constant(geo.mesh, vec), None


def mean_edge_length(mesh: dolfinx.mesh.Mesh, comm: MPI.Intracomm) -> float:
    """The mean length of the mesh's edges, in mesh units, over every edge (each counted once,
    by the rank that owns it). Collective."""
    mesh.topology.create_entities(1)
    mesh.topology.create_connectivity(1, mesh.topology.dim)
    imap = mesh.topology.index_map(1)
    edges = np.arange(imap.size_local, dtype=np.int32)
    # Geometry nodes of each edge; the first two are its vertices (higher-order meshes add more).
    nodes = dolfinx.mesh.entities_to_geometry(mesh, 1, edges)
    x = mesh.geometry.x
    local = float(np.linalg.norm(x[nodes[:, 1]] - x[nodes[:, 0]], axis=1).sum())
    total = comm.allreduce(local, op=MPI.SUM)
    count = comm.allreduce(imap.size_local, op=MPI.SUM)
    return total / count


def build_conductivity(
    ep: EPConfig,
    geo: CLIGeometry,
    fibers: FibersConfig,
    conductivities: dict[str, Any] | None = None,
) -> Any:
    """The conductivity tensor ``M`` (a float without fibers) of ``conductivities``.

    ``conductivities`` (``g_il``, ``g_it``, ``g_el``, ``g_et``, and ``g_in``, ``g_en`` when
    orthotropic) defaults to the preset and ``sigma_*`` of ``[ep.conductivity]``; a calibrated
    set must be passed (:func:`beat.cli.calibration.conductivities`). Orthotropic
    conductivities take the sheets from :func:`build_sheets`.
    """
    g = ep.conductivity.resolved() if conductivities is None else conductivities
    f0 = build_fibers(geo, fibers)
    orthotropic = is_orthotropic(g)
    if f0 is None:
        if orthotropic:
            build_sheets(geo, fibers)  # raises: no fibers
        pair = {k: g[k] for k in ("g_il", "g_it", "g_el", "g_et")}
        s_l, _ = get_harmonic_mean_conductivity(ep.chi, **pair)
        return float(s_l)
    if not orthotropic:
        return define_conductivity_tensor(chi=ep.chi, f0=f0, **g)
    s0, n0 = build_sheets(geo, fibers)
    return define_conductivity_tensor(chi=ep.chi, f0=f0, s0=s0, n0=n0, **g)
