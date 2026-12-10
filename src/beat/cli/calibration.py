"""``[ep.conductivity] calibrate``: the conductivities that give target conduction velocities.

The conductivities are scaled by :func:`beat.conduction_velocity.calibrate_conductivities` until
plane waves along and across the fibres of a slab travel at the targets. The slab shares with the
run its element size ``dx`` (the mesh's mean edge length), the time step ``dt``, ``C_m``, ``chi``,
the cell model and its scheme (the numpy step). The rest is beat's default, whatever the run
uses: a 3-D slab of tetrahedra, Strang splitting with plain (not merged) half-steps, the theta
PDE at theta = 0.5 and a consistent mass matrix. A run that differs from it there (another PDE
type or theta, a lumped mass, Godunov splitting, a mesh of dimension below 3) gets a warning that
names each difference, since its velocities may then miss the targets. Merged Strang half-steps,
the CLI's default for Strang, are not warned about: like plain Strang they are second order.

That takes minutes, so the result is cached in ``<cache_dir>/calibration/<hash16>.json``, keyed
by everything it depends on: the ``.ode`` file's contents, the scheme, the parameters and the
states the slab runs with; the targets, the start's conductivities and ``rtol``; and ``dx`` (to
12 significant digits), ``dt``, ``C_m`` and ``chi``. ``--overwrite`` leaves the folder alone: a
cached result is valid for its key whatever run wrote it.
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
from .cellmodel import CellModel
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


def numerics_differences(conf: Config, tdim: int) -> list[str]:
    """How the run's numerics differ from the calibration slab's (empty if it does not).

    The slab is 3-D, split by Strang, with the theta PDE at theta = 0.5 and a consistent mass.
    """
    solver = conf.solver
    differences: list[str] = []
    if solver.pde.type != "theta":
        differences.append(f"solver.pde.type = {solver.pde.type!r} (the slab: 'theta')")
    elif solver.pde.theta != 0.5:
        differences.append(f"solver.pde.theta = {solver.pde.theta:g} (the slab: 0.5)")
    if getattr(solver.pde, "lump_mass", False):
        differences.append("solver.pde.lump_mass = true (the slab: a consistent mass)")
    if solver.splitting != "strang":
        differences.append(f"solver.splitting = {solver.splitting!r} (the slab: 'strang')")
    if tdim < 3:
        differences.append(f"a {tdim}-D mesh (the slab: 3-D tetrahedra)")
    return differences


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
    missed = {
        d: (key["targets"][d], v)
        for d, v in result.velocities.items()
        if abs(v / key["targets"][d] - 1.0) > calibrate.rtol
    }
    if missed:
        logger.warning(
            "The calibrated velocities miss their targets by more than rtol = "
            f"{calibrate.rtol:g}: "
            + ", ".join(f"{d} {v:.4g} mm/ms (target {t:.4g})" for d, (t, v) in missed.items()),
        )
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
    differences = numerics_differences(conf, geo.mesh.topology.dim)
    if differences and comm.rank == 0:
        logger.warning(
            "ep.conductivity.calibrate measures the velocities on a slab with numerics unlike this "
            "run, so the run's velocities will differ from the targets: " + "; ".join(differences),
        )
    outcome: tuple[str, Any] | None = None
    original: Exception | None = None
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
            logger.exception("Calibrating the conductivities failed")
            original = e
            outcome = ("config" if isinstance(e, ConfigError) else "error", str(e) or repr(e))
    status, payload = comm.bcast(outcome, root=0)
    if status == "config":
        raise ConfigError(payload) from original
    if status == "error":
        raise RuntimeError(f"Calibrating the conductivities failed: {payload}") from original
    return {k: payload[k] * ureg("S/m") for k in KEYS}


def conductivities(
    conf: Config,
    geo: CLIGeometry,
    comm: MPI.Intracomm,
    cell_model: CellModel,
) -> dict[str, Quantity]:
    """The conductivities of ``[ep.conductivity]``: the preset and ``sigma_*``, or the
    calibrated ones, cached under ``output.folder``. Collective."""
    if conf.ep.conductivity.calibrate is None:
        return conf.ep.conductivity.resolved()
    return calibrated_conductivities(conf, cell_model, geo, comm, conf.output.folder)
