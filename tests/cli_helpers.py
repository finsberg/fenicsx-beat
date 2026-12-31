"""Shared fixtures/data for the CLI tests."""

from pathlib import Path
from typing import Any, Sequence

from mpi4py import MPI

import numpy as np
import toml

MITCHELL_SCHAEFFER_ODE = """
parameters(
    tau_in = 0.3,
    tau_out = 6.0,
    tau_open = 120.0,
    tau_close = 150.0,
    v_gate = 0.13
)
states(
    v = 0.0,
    h = 1.0
)

h_inf = Conditional(Lt(v, v_gate), 1.0, 0.0)
tau_h = Conditional(Lt(v, v_gate), tau_open, tau_close)

dv_dt = h * (v**2 * (1.0 - v)) / tau_in - v / tau_out
dh_dt = (h_inf - h) / tau_h
"""


def minimal_config_dict(
    tmp_path,
    box: Sequence[float] = (0.3, 0.3),
    **overrides: Any,
) -> dict[str, Any]:
    """A tiny valid config (2D unit square, Mitchell-Schaeffer, 3 steps).

    Writes the cell model and the activation recipe, a box from the origin to ``box`` (as many
    coordinates as the mesh has), into ``tmp_path``. ``activation=None`` leaves the PDE without a
    stimulus.
    """
    tmp_path.mkdir(parents=True, exist_ok=True)
    ode = tmp_path / "ms.ode"
    ode.write_text(MITCHELL_SCHAEFFER_ODE)
    recipe = tmp_path / "activation.toml"
    source = {"type": "box", "min": [0.0] * len(box), "max": list(box)}
    recipe.write_text(toml.dumps({"source": [source]}))
    data: dict[str, Any] = {
        "geometry": {"type": "rectangle", "lx": 1.0, "ly": 1.0, "dx": 0.25, "unit": "mm"},
        # explicit: rush_larsen_2 (the default) steps v explicitly and blows up at this dt/stimulus
        "cell": {"ode_file": str(ode), "v_name": "v", "scheme": "generalized_rush_larsen"},
        "activation": {
            "file": str(recipe),
            "method": "stimulus",
            "amplitude": "50000 uA/cm**3",
            "duration": "1 ms",
        },
        "solver": {"dt": "0.1 ms", "end_time": "0.3 ms"},
        "output": {"folder": str(tmp_path / "output"), "save_every": "0.1 ms"},
    }
    for key, value in overrides.items():
        data[key] = {**data.get(key, {}), **value} if isinstance(value, dict) else value
    return data


def without_activation(cfg) -> None:
    """Rewrite the config file ``cfg`` without its activation, which an older beat's
    ``[[stimulus]]`` cannot be compared with."""
    data = toml.loads(cfg.read_text())
    for table in ("stimulus", "activation"):
        data.pop(table, None)
    cfg.write_text(toml.dumps(data))


def in_input_order(function) -> np.ndarray:
    """The values of ``function`` on the whole mesh, the same on every rank, in an order that
    does not depend on how the mesh was partitioned.

    Two builds of one mesh in parallel can be partitioned and numbered differently, so
    ``x.array`` of two runs is not comparable entry by entry. Here every cell's dofs are taken
    in the cell's own order and the cells in their input order (``original_cell_index``), which
    is the same for every build of the mesh. A dof shared by several cells appears once per
    cell. Exact for elements with at most one dof per entity, such as P1, P2, DG and quadrature
    elements; a space with a single global dof (a real unknown) is returned as it is.
    """
    V = function.function_space
    if V.dofmap.index_map.size_global == 1:
        return function.x.array.copy()
    mesh = V.mesh
    tdim = mesh.topology.dim
    num_cells = mesh.topology.index_map(tdim).size_local
    bs = V.dofmap.bs
    values = function.x.array.reshape(-1, bs)[V.dofmap.list[:num_cells]]
    cells = np.concatenate(mesh.comm.allgather(mesh.topology.original_cell_index[:num_cells]))
    values = np.concatenate(mesh.comm.allgather(values))
    return values[np.argsort(cells, kind="stable")].ravel()


def put_sources_in_config(cfg: Path) -> None:
    """Move the sources of the ``activation.toml`` beside ``cfg`` into it (on rank 0)."""
    if MPI.COMM_WORLD.rank == 0:
        recipe = cfg.with_name("activation.toml")
        data = toml.loads(cfg.read_text())
        del data["activation"]["file"]
        data["activation"] |= toml.loads(recipe.read_text())
        cfg.write_text(toml.dumps(data))
        recipe.unlink()
    MPI.COMM_WORLD.barrier()
