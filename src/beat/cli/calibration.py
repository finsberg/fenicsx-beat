"""``[ep.conductivity] calibrate``: the conductivities that give target conduction velocities.

The conductivities are scaled by :func:`beat.conduction_velocity.calibrate_conductivities` until
plane waves along and across the fibres of a slab, discretised as the run is (the mesh's mean
edge length, the run's time step), travel at the targets. That takes minutes, so the result is
cached in ``<cache_dir>/calibration/<hash16>.json``, keyed by everything it depends on: the
``.ode`` file's contents, the scheme, the parameters and the states the slab runs with; the
targets, the start's conductivities and ``rtol``; and ``dx`` (to 12 significant digits), ``dt``,
``C_m`` and ``chi``. ``--overwrite`` leaves the folder alone: a cached result is valid for its
key whatever run wrote it.
"""

import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any

from mpi4py import MPI

import numpy as np
from pint import Quantity

from ..units import ureg
from .cellmodel import CellModel, _state_names, load_module
from .config import Config, ConfigError, FieldRef, ms
from .geometry import CLIGeometry, mean_edge_length, mesh_unit

logger = logging.getLogger(__name__)

#: The folder (under the cache directory, the output folder) of the cached calibrations
FOLDER = "calibration"
KEYS = ("g_il", "g_it", "g_el", "g_et")


def _key(conf: Config, cell: CellModel, dx_mm: float) -> dict[str, Any]:
    """Everything the calibration depends on, JSON-able.

    The slab runs the cell's base parameters (``[cell] parameters``; one given as a field at the
    model default, region overrides left out) and the model's default states, with the numpy
    step.
    """
    from ..conductivities import default_conductivities

    calibrate = conf.ep.conductivity.calibrate
    assert calibrate is not None
    plain = {p: v for p, v in conf.cell.parameters.items() if not isinstance(v, FieldRef)}
    parameters = np.asarray(cell.module["init_parameter_values"](**plain), dtype=float)
    states = np.asarray(cell.module["init_state_values"](), dtype=float)
    start = default_conductivities(calibrate.start)
    key: dict[str, Any] = {
        "ode": hashlib.sha256(Path(cell.ode_file).read_bytes()).hexdigest(),
        "scheme": cell.scheme,
        "v_index": cell.v_index,
        "parameters": parameters.tolist(),
        "states": states.tolist(),
        "targets": {
            "longitudinal": float(calibrate.longitudinal.to("mm/ms").magnitude),
            "transverse": float(calibrate.transverse.to("mm/ms").magnitude),
        },
        "start": {k: float(start[k].to("S/m").magnitude) for k in KEYS},
        "rtol": calibrate.rtol,
        "dx": f"{dx_mm:.12g}",
        "dt": ms(conf.solver.dt),
        "C_m": float(conf.ep.C_m.to("uF/cm**2").magnitude),
        "chi": float(conf.ep.chi.to("1/cm").magnitude),
    }
    if conf.cell.stiff_states:  # the generated step differs (as for the cell-model cache)
        key["stiff_states"] = conf.cell.stiff_states
    return key


def _read_cached(path: Path, key: dict[str, Any]) -> dict[str, float] | None:
    """The cached conductivities (S/m) at ``path`` if it holds ``key``; never raises."""
    try:
        record = json.loads(path.read_text())
        if record.get("key") != key:
            return None
        return {k: float(record["conductivities"][k]) for k in KEYS}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def _calibrate(conf: Config, cell: CellModel, key: dict[str, Any], path: Path) -> dict[str, float]:
    """Run the calibration on this rank alone and cache it atomically at ``path``."""
    from .. import conduction_velocity
    from ..conductivities import default_conductivities

    calibrate = conf.ep.conductivity.calibrate
    assert calibrate is not None
    start = {**default_conductivities(calibrate.start), "chi": conf.ep.chi}
    logger.info(
        f"Calibrating the conductivities to {key['targets']['longitudinal']:g} / "
        f"{key['targets']['transverse']:g} mm/ms (dx {key['dx']} mm, dt {key['dt']:g} ms)",
    )
    result = conduction_velocity.calibrate_conductivities(
        calibrate.longitudinal,
        calibrate.transverse,
        conductivities=start,
        rtol=calibrate.rtol,
        fun=cell.fun,
        init_states=np.asarray(key["states"], dtype=float),
        parameters=np.asarray(key["parameters"], dtype=float),
        v_index=cell.v_index,
        dx=float(key["dx"]),  # the key's 12 digits: the result is the one its key names
        dt=key["dt"],
        C_m=conf.ep.C_m,
        comm=MPI.COMM_SELF,
    )
    values = {k: float(ureg.Quantity(result.conductivities[k]).to("S/m").magnitude) for k in KEYS}
    record = {
        "key": key,
        "conductivities": values,
        "scales": dict(result.scales),
        "velocities": dict(result.velocities),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(record, indent=2))
    os.replace(tmp, path)
    logger.info(f"Calibrated conductivities (S/m): {values}; cached in {path}")
    return values


def calibrated_conductivities(
    conf: Config,
    cell_model: CellModel,
    geo: CLIGeometry,
    comm: MPI.Intracomm,
    cache_dir: Path,
) -> dict[str, Quantity]:
    """The conductivities ``g_il``, ``g_it``, ``g_el``, ``g_et`` of ``[ep.conductivity]
    calibrate``, from ``<cache_dir>/calibration/`` when they are cached.

    Collective: the mesh's mean edge length is taken on every rank, the calibration (or the
    cache read) runs on rank 0 alone and its result, or its error, is broadcast, so that every
    rank returns the same values or raises together.
    """
    unit = mesh_unit(conf, geo)
    dx_mm = float(ureg.Quantity(mean_edge_length(geo.mesh, comm), unit).to("mm").magnitude)
    outcome: tuple[str, Any] | None = None
    if comm.rank == 0:
        try:
            key = _key(conf, cell_model, dx_mm)
            h = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]
            path = Path(cache_dir) / FOLDER / f"{h}.json"
            values = _read_cached(path, key)
            if values is None:
                values = _calibrate(conf, cell_model, key, path)
            else:
                logger.info(f"Reusing the calibrated conductivities in {path}")
            outcome = ("ok", values)
        except Exception as e:  # noqa: BLE001 - raised on every rank below
            outcome = ("config" if isinstance(e, ConfigError) else "error", str(e) or repr(e))
    status, payload = comm.bcast(outcome, root=0)
    if status == "config":
        raise ConfigError(payload)
    if status == "error":
        raise RuntimeError(f"Calibrating the conductivities failed: {payload}")
    return {k: payload[k] * ureg("S/m") for k in KEYS}


def _cell_model(conf: Config, cache_dir: Path, comm: MPI.Intracomm) -> CellModel:
    """The cell model's module, step and ``v`` index, without its states or parameters."""
    module = load_module(conf.cell, cache_dir, comm)
    names = _state_names(module)
    return CellModel(
        module=module,
        fun=module[conf.cell.scheme],
        state_names=names,
        v_index=names.index(conf.cell.v_name),
        init_states={},
        parameters={},
        region_ids={},
        ode_file=conf.cell.ode_file,
        scheme=conf.cell.scheme,
    )


def conductivities(
    conf: Config,
    geo: CLIGeometry,
    comm: MPI.Intracomm,
    cell_model: CellModel | None = None,
) -> dict[str, Quantity]:
    """The conductivities of ``[ep.conductivity]``: the preset and ``sigma_*``, or the
    calibrated ones, cached under ``output.folder`` (the cell model is loaded from its cache
    when not given). Collective."""
    if conf.ep.conductivity.calibrate is None:
        return conf.ep.conductivity.resolved()
    folder = conf.output.folder
    cell = cell_model if cell_model is not None else _cell_model(conf, folder, comm)
    return calibrated_conductivities(conf, cell, geo, comm, folder)
