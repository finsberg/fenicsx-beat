"""PDE stimuli from the sources of ``activation.toml`` (``[activation] method = "stimulus"``).

There are three kinds of source. A ``volume`` of tissue (box, point, random_endocardial, a marker
on cells) and a ``surface`` (a marker on facets) take a current through the tissue; a ``membrane``
source (durrer, field) takes a current through the membrane, at a time of each cell's own. One
amplitude serves every source.
"""

import contextlib
import logging
from dataclasses import dataclass, field
from typing import Callable, Iterator, Literal

from mpi4py import MPI

import dolfinx
import numpy as np
import pint
import ufl

from ..activation_sequence import _amplitude as membrane_current_density
from ..stimulation import (
    Stimulus,
    compute_stimulus_unit,
    convert_chi,
    generate_random_activation,
    get_dZ,
)
from ..units import ureg
from ..utils import interpolation_points
from .activation import field_times, random_points, source_cells
from .config import Config, ConfigError, ms
from .geometry import CLIGeometry, get_marker
from .sources import (
    MEMBRANE_SOURCES,
    BoxSource,
    DurrerSource,
    FieldSource,
    MarkerSource,
    PointSource,
    RandomEndocardialSource,
    Recipe,
    Source,
    source_name,
)

logger = logging.getLogger(__name__)

#: The amplitude of the membrane sources without an ``activation.amplitude``
MEMBRANE_AMPLITUDE = "40 uA/cm**2"

Kind = Literal["volume", "surface", "membrane"]


@dataclass
class StimulusSet:
    stimuli: list[Stimulus] = field(default_factory=list)
    updates: list[Callable[[], None]] = field(default_factory=list)


@contextlib.contextmanager
def _naming(source: str) -> Iterator[None]:
    """Name ``source`` in the ConfigErrors of the block."""
    try:
        yield
    except ConfigError as e:
        raise ConfigError(f"{source}: {e}") from e


def _kind(source: Source, geo: CLIGeometry) -> Kind:
    if source.type in MEMBRANE_SOURCES:
        return "membrane"
    if not isinstance(source, MarkerSource):
        return "volume"
    _, dim = get_marker(geo, source.marker)
    tdim = geo.mesh.topology.dim
    if dim == tdim and geo.cfun is not None:
        return "volume"
    if dim == tdim - 1 and geo.ffun is not None:
        return "surface"
    raise ConfigError(f"Marker {source.marker!r} (dim {dim}) must be a facet or cell marker")


def _check_one_amplitude(names: list[str], kinds: list[Kind]) -> None:
    """Refuse a marker on facets beside a source of another kind: its uA/cm**2 of tissue
    surface is not the uA/cm**3 of a volume, nor the uA/cm**2 of membrane."""
    taken = {"volume": "uA/cm**3 of tissue", "membrane": "a current through the membrane"}
    other = next((i for i, kind in enumerate(kinds) if kind != "surface"), None)
    if "surface" in kinds and other is not None:
        raise ConfigError(
            f"{names[kinds.index('surface')]} is on facets and takes uA/cm**2 of tissue surface, "
            f"{names[other]} takes {taken[kinds[other]]}: they cannot share activation.amplitude",
        )


def _tissue_amplitude(conf: Config, kind: Kind, mesh_unit: str) -> float:
    """Same scaling as beat.stimulation.define_stimulus: amplitude / chi in mesh units."""
    assert conf.activation is not None and conf.activation.amplitude is not None  # check_recipe
    amplitude = conf.activation.amplitude
    dim = {"surface": 2, "volume": 3}[kind]
    try:
        current: pint.Quantity = ureg.Quantity(amplitude) / convert_chi(conf.ep.chi, mesh_unit)
        return float(current.to(compute_stimulus_unit(dim, mesh_unit)).magnitude)
    except pint.DimensionalityError as e:
        raise ConfigError(
            f"activation.amplitude {amplitude!r} has the wrong dimension for a source on a "
            f"{kind} of tissue; expected uA/cm**{dim}",
        ) from e


def _pulses(
    time: dolfinx.fem.Constant,
    starts: list[float],
    duration: float,
    amp: float,
) -> ufl.core.expr.Expr:
    terms = [
        ufl.conditional(ufl.And(ufl.ge(time, s), ufl.le(time, s + duration)), amp, 0.0)
        for s in starts
    ]
    return sum(terms[1:], terms[0])


def _marked_cells(source: MarkerSource, geo: CLIGeometry) -> np.ndarray:
    assert geo.cfun is not None  # _kind
    cells = geo.cfun.find(get_marker(geo, source.marker)[0])
    return cells[cells < geo.mesh.topology.index_map(geo.mesh.topology.dim).size_local]


def _random(
    source: RandomEndocardialSource,
    geo: CLIGeometry,
    time: dolfinx.fem.Constant,
    starts: list[float],
    duration: float,
    amp: float,
    out: StimulusSet,
) -> None:
    mesh = geo.mesh
    chosen = random_points(source, geo)
    exprs = [
        generate_random_activation(
            mesh=mesh,
            time=time,
            points=chosen.points[:, : mesh.geometry.dim],
            delays=chosen.delays_ms,
            stim_start=s,
            stim_duration=duration,
            stim_amplitude=amp,
            tol=source.tol,
        )
        for s in starts
    ]
    # As in demos/ukb_atlas.py: interpolate the (large) expression into DG0 each step instead
    # of assembling it inside the PDE form.
    W = dolfinx.fem.functionspace(mesh, ("DG", 0))
    stim = dolfinx.fem.Function(W, name="I_s")
    expression = dolfinx.fem.Expression(sum(exprs[1:], exprs[0]), interpolation_points(W))
    out.updates.append(lambda: stim.interpolate(expression))
    out.stimuli.append(Stimulus(expr=stim, dZ=ufl.dx(domain=mesh), marker=None))


def _cell_times(times: dolfinx.fem.Function, name: str) -> dolfinx.fem.Function:
    """The P1 ``times`` at the midpoint of each cell (DG0); inf, i.e. never, in a cell with a
    node that has no finite time. ``name`` is the source's, for the log."""
    mesh = times.function_space.mesh
    W = dolfinx.fem.functionspace(mesh, ("DG", 0))
    out = dolfinx.fem.Function(W, name="stimulus_time")
    at_midpoint = times.x.array[times.function_space.dofmap.list].mean(axis=1)
    at_midpoint[~np.isfinite(at_midpoint)] = np.inf
    out.x.array[W.dofmap.list[:, 0]] = at_midpoint
    cells = mesh.topology.index_map(mesh.topology.dim)
    never = int(np.sum(np.isinf(at_midpoint[: cells.size_local])))
    never = mesh.comm.allreduce(never, op=MPI.SUM)
    if never:
        logger.warning(
            f"{name}: {never} of the {cells.size_global} cells have a node without a finite "
            "time and are not stimulated",
        )
    return out


def membrane_stimulus(
    times: dolfinx.fem.Function,
    conf: Config,
    geo: CLIGeometry,
    time: dolfinx.fem.Constant,
    unit: str,
    starts: list[float],
) -> Stimulus:
    """The current that switches on each cell at its time in ``times`` (DG0, ms; inf is never)
    after each of ``starts``.

    As :meth:`beat.activation_sequence.EndocardialActivation.stimulus`, each pulse is averaged
    over a window of the time step centred on ``time``, so every cell receives the same charge.
    """
    assert conf.activation is not None
    amp = membrane_current_density(
        ureg.Quantity(conf.activation.amplitude or MEMBRANE_AMPLITUDE),
        unit,
        conf.ep.chi,
    )
    duration = ms(conf.activation.duration)
    dt = dolfinx.fem.Constant(geo.mesh, dolfinx.default_scalar_type(ms(conf.solver.dt)))

    def overlap(start: float) -> ufl.core.expr.Expr:
        t_on = times + start
        length = ufl.min_value(time + dt / 2, t_on + duration) - ufl.max_value(time - dt / 2, t_on)
        return ufl.max_value(length, 0.0)

    on = [overlap(s) for s in starts]
    return Stimulus(expr=amp * sum(on[1:], on[0]) / dt, dZ=ufl.dx(domain=geo.mesh))


def build_stimuli(
    conf: Config,
    recipe: Recipe | None,
    geo: CLIGeometry,
    time: dolfinx.fem.Constant,
    unit: str,
    t_end_ms: float,
    *,
    comm: MPI.Intracomm,
) -> StimulusSet:
    """The stimuli of the ``recipe``'s sources, for every beat that starts before ``t_end_ms``.

    None without ``[activation]`` or with another method than ``"stimulus"``. ``unit`` is the
    mesh's. The recipe must have passed :func:`beat.cli.sources.check_recipe`.
    """
    out = StimulusSet()
    activation = conf.activation
    if activation is None:
        logger.warning("No [activation] configured: the tissue will not be stimulated by the PDE")
        return out
    if activation.method != "stimulus":
        return out
    assert recipe is not None

    names = [source_name(i, source) for i, source in enumerate(recipe.source)]
    kinds: list[Kind] = []
    for name, source in zip(names, recipe.source):
        with _naming(name):
            kinds.append(_kind(source, geo))
    _check_one_amplitude(names, kinds)

    # One form takes one object as the subdomain data of all its cell integrals, and sources may
    # overlap: each has its own subdomain of the same list.
    subdomains: list[tuple[int, np.ndarray]] = []
    for i, source in enumerate(recipe.source):
        with _naming(names[i]):
            if isinstance(source, (BoxSource, PointSource)):
                subdomains.append((i + 1, source_cells(source, geo, unit)))
            elif isinstance(source, MarkerSource) and kinds[i] == "volume":
                subdomains.append((i + 1, _marked_cells(source, geo)))
    dx = ufl.Measure("dx", domain=geo.mesh, subdomain_data=subdomains)

    duration = ms(activation.duration)
    beats = activation.starts_ms(t_end_ms)
    for i, source in enumerate(recipe.source):
        starts = [beat + ms(source.time) for beat in beats]
        with _naming(names[i]):
            if isinstance(source, DurrerSource):
                raise ConfigError("a durrer source as a stimulus is not available yet")
            if isinstance(source, FieldSource):
                times = _cell_times(field_times(source.field, conf, geo, comm), names[i])
                out.stimuli.append(membrane_stimulus(times, conf, geo, time, unit, starts))
                continue
            amp = _tissue_amplitude(conf, kinds[i], unit)
            if isinstance(source, RandomEndocardialSource):
                _random(source, geo, time, starts, duration, amp, out)
                continue
            pulses = _pulses(time, starts, duration, amp)
            if kinds[i] == "surface":
                assert geo.ffun is not None and isinstance(source, MarkerSource)  # _kind
                value, _ = get_marker(geo, source.marker)
                out.stimuli.append(Stimulus(pulses, get_dZ(geo.mesh, geo.ffun), value))
            else:
                out.stimuli.append(Stimulus(pulses, dx, i + 1))
    return out
