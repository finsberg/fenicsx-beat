"""Fields by name: from the ``[fields.<name>]`` table, else from the geometry file."""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mpi4py import MPI

import dolfinx
import numpy as np

from .config import Config, ConfigError
from .geometry import CLIGeometry

logger = logging.getLogger(__name__)

#: Distance from a legend value within which a field's value belongs to it (as cardiac-geometriesx).
VALUE_TOL = 1e-8


@dataclass(slots=True)
class Field:
    """A field found by :func:`lookup_field`: its function, legend, where it came from and the
    unit of its values."""

    function: dolfinx.fem.Function
    values: dict[str, float] | None
    source: str  # "config" ([fields.<name>]) or "geometry"
    unit: str | None = None


def _check_legend(
    name: str,
    function: dolfinx.fem.Function,
    values: dict[str, float],
    comm: MPI.Intracomm,
) -> None:
    """Refuse a function with a value (on a dof any rank owns) away from every legend value."""
    if not values:
        raise ConfigError(f"field {name!r} has an empty legend")
    legend = np.array(sorted(values.values()), dtype=float)
    V = function.function_space
    n = V.dofmap.index_map.size_local * V.dofmap.index_map_bs
    x = function.x.array[:n].real.ravel()
    off = np.min(np.abs(x[:, None] - legend[None, :]), axis=1) if x.size else x
    worst = comm.allreduce(float(off.max()) if off.size else 0.0, op=MPI.MAX)
    if worst > VALUE_TOL:
        raise ConfigError(f"field {name!r} has values outside its legend {values}")


def lookup_field(name: str, conf: Config, geo: CLIGeometry, comm: MPI.Intracomm) -> Field:
    """The field ``name``: ``[fields.<name>]`` if the config has one, else the geometry's own.

    Collective. A field with a legend (``values``) must hold only the legend's numbers.
    Raises :class:`ConfigError` for an unknown name, an entry that is not a function, a file
    that is not of this mesh and values outside the legend.
    """
    values: dict[str, float] | None
    unit: str | None
    if name in conf.fields:
        from cardiac_geometries.convert import read_field

        table = conf.fields[name]
        try:
            function = read_field(Path(table.file), geo.mesh, name, table.name, table.element)
        except ValueError as e:
            raise ConfigError(f"[fields.{name}]: {e}") from e
        values, unit, source = table.values, table.unit, "config"
        logger.info("Field %r from [fields.%s] (%s in %s)", name, name, table.name, table.file)
    elif name in geo.additional_data:
        data: Any = geo.additional_data[name]
        if not isinstance(data, dolfinx.fem.Function):
            raise ConfigError(
                f"field {name!r} of the geometry file is not a function "
                f"(it is a {type(data).__name__})",
            )
        function = data
        info = geo.additional_data_info.get(name) or {}
        values, unit = info.get("values"), info.get("unit")
        source = "geometry"
        logger.info("Field %r from the geometry file", name)
    else:
        known = sorted(set(conf.fields) | set(geo.additional_data))
        raise ConfigError(
            f"unknown field {name!r}: the geometry file and [fields] hold {known}",
        )
    if values is not None:
        _check_legend(name, function, values, comm)
    return Field(function=function, values=values, source=source, unit=unit)


def p1_values(name: str, field: Field, V: dolfinx.fem.FunctionSpace) -> np.ndarray:
    """The field's values at every dof of the scalar P1 space ``V`` (ghosts included)."""
    fs = field.function.function_space
    try:
        element = fs.element.basix_element
    # a quadrature (or mixed) element has no Basix element: RuntimeError as documented, but
    # dolfinx 0.12's binding raises ValueError
    except (RuntimeError, ValueError) as e:
        raise ConfigError(
            f"field {name!r} must be a scalar P1 field; it is not a Lagrange field ({e})",
        ) from e
    if element.discontinuous or element.degree != 1 or fs.dofmap.index_map_bs != 1:
        bs = fs.dofmap.index_map_bs
        shape = f"a vector (block size {bs})" if bs != 1 else "scalar"
        kind = "discontinuous" if element.discontinuous else "continuous"
        raise ConfigError(
            f"field {name!r} must be a scalar P1 field; it is {shape}, {kind}, of "
            f"degree {element.degree}",
        )
    g = dolfinx.fem.Function(V)
    g.interpolate(field.function)
    return np.array(g.x.array.real, dtype=float)
