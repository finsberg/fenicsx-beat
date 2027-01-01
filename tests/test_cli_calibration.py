"""``[ep.conductivity] calibrate``: conductivities tuned to target velocities, cached by content.

``beat.conduction_velocity.calibrate_conductivities`` runs plane waves on a slab and takes
minutes, so every test here but one coarse one replaces it with a recording stub.
"""

import json
import logging
import math

from mpi4py import MPI

import dolfinx
import numpy as np
import pytest
import toml
from cli_helpers import MITCHELL_SCHAEFFER_ODE, minimal_config_dict

import beat.conduction_velocity as cv
from beat.cli import TEMPLATES_DIR
from beat.cli.calibration import calibrated_conductivities, cube_side
from beat.cli.cellmodel import build_cell_model
from beat.cli.config import ConfigError
from beat.cli.geometry import build_geometry, mean_edge_length
from beat.cli.overrides import load_config, physics_hash
from beat.units import ureg

#: What the stub "calibrates" to, in S/m
STUB = {"g_il": 0.31, "g_it": 0.051, "g_el": 0.71, "g_et": 0.29}
#: The sheet normal's pair the stub returns for an orthotropic calibration
STUB_NORMAL = {"g_in": 0.021, "g_en": 0.13}


class Recorder:
    """Stands in for ``calibrate_conductivities``: records each call's arguments."""

    def __init__(self):
        self.calls: list[dict] = []

    def __call__(
        self,
        target_longitudinal,
        target_transverse,
        target_normal=None,
        *,
        conductivities,
        rtol,
        **kw,
    ):
        self.calls.append(
            {
                "targets": (target_longitudinal, target_transverse),
                "target_normal": target_normal,
                "conductivities": conductivities,
                "rtol": rtol,
                **kw,
            },
        )
        values = dict(STUB) if target_normal is None else {**STUB, **STUB_NORMAL}
        return cv.CalibrationResult(
            conductivities={
                **{k: v * ureg("S/m") for k, v in values.items()},
                "chi": conductivities["chi"],
            },
            scales={"longitudinal": 1.5, "transverse": 2.0},
            velocities={"longitudinal": 0.6, "transverse": 0.3},
        )


@pytest.fixture
def stub(monkeypatch):
    recorder = Recorder()
    monkeypatch.setattr(cv, "calibrate_conductivities", recorder)
    return recorder


@pytest.fixture
def shared(tmp_path):
    """Rank 0's ``tmp_path`` on every rank, for tests that write on rank 0 only."""
    return MPI.COMM_WORLD.bcast(tmp_path, root=0)


CALIBRATE = {"longitudinal": 0.6, "transverse": "0.3 mm/ms"}


def write_cfg(folder, calibrate=None, ode=MITCHELL_SCHAEFFER_ODE, **over):
    """A minimal config with ``calibrate`` (written on rank 0), loaded on every rank."""
    comm = MPI.COMM_WORLD
    path = folder / "config.toml"
    if comm.rank == 0:
        ep = {"conductivity": {"calibrate": calibrate or CALIBRATE}, **over.pop("ep", {})}
        data = minimal_config_dict(folder, ep=ep, **over)
        (folder / "ms.ode").write_text(ode)
        path.write_text(toml.dumps(data))
    comm.barrier()
    return load_config(path, environ={})


def calibrate(conf, cache, cell_conf=None):
    comm = MPI.COMM_WORLD
    geo = build_geometry(conf.geometry, comm)
    cell = build_cell_model(cell_conf or conf.cell, conf.output.folder, comm)
    return calibrated_conductivities(conf, cell, geo, comm, cache)


def defaults(conf, **values):
    """The ``.ode``'s default parameters, in the generated module's order, with ``values``."""
    cell = build_cell_model(
        conf.cell.model_copy(update={"parameters": {}}),
        conf.output.folder,
        MPI.COMM_SELF,
    )
    return cell.module["init_parameter_values"](**values)


def num_calls(stub) -> int:
    """How often the stub ran, on any rank (only rank 0 calibrates)."""
    return MPI.COMM_WORLD.allreduce(len(stub.calls), op=MPI.SUM)


def square_edge_mean(n: int, side: float = 1.0) -> float:
    """Mean edge length of dolfinx's unit square of ``n x n`` squares, each cut by a diagonal."""
    h = side / n
    axis_edges = 2 * n * (n + 1)
    diagonals = n * n
    return (axis_edges * h + diagonals * h * math.sqrt(2)) / (axis_edges + diagonals)


def test_mean_edge_length():
    comm = MPI.COMM_WORLD
    mesh = dolfinx.mesh.create_unit_square(comm, 4, 4)
    assert mean_edge_length(mesh, comm) == pytest.approx(square_edge_mean(4), rel=1e-12)


@pytest.mark.parametrize(
    ("dim", "cell_type"),
    [
        (2, dolfinx.mesh.CellType.triangle),
        (2, dolfinx.mesh.CellType.quadrilateral),
        (3, dolfinx.mesh.CellType.tetrahedron),
        (3, dolfinx.mesh.CellType.hexahedron),
    ],
)
def test_the_slab_has_the_cubes_of_a_structured_mesh(dim, cell_type):
    """The slab's cube side is the side of the cubes (squares) of a structured mesh with the
    mesh's mean edge length, not the mean edge length (a tetrahedral mesh's is ~1.28 times its
    cube side, so a slab of cubes that size would be coarser than the mesh)."""
    from beat.geometry import get_2D_slab_mesh, get_3D_slab_mesh

    comm = MPI.COMM_WORLD
    h = 0.25
    if dim == 2:
        mesh = get_2D_slab_mesh(comm, dx=h, Lx=20.0, Ly=7.0, cell_type=cell_type)
    else:
        mesh = get_3D_slab_mesh(comm, dx=h, Lx=20.0, Ly=7.0, Lz=3.0, cell_type=cell_type)
    # the boundary's cells have fewer diagonals than the lattice, so slightly finer
    assert cube_side(mean_edge_length(mesh, comm), cell_type) == pytest.approx(h, rel=0.01)


def test_calibration_is_cached(shared, stub):
    comm = MPI.COMM_WORLD
    conf = write_cfg(shared / "a", geometry={"unit": "cm"})
    first = calibrate(conf, shared / "cache")
    assert num_calls(stub) == 1
    files = sorted((shared / "cache" / "calibration").glob("*.json"))
    assert len(files) == 1 and len(files[0].stem) == 16
    assert {k: v.to("S/m").magnitude for k, v in first.items()} == pytest.approx(STUB)
    record = json.loads(files[0].read_text())
    assert record["conductivities"] == pytest.approx(STUB)
    assert "key" in record

    second = calibrate(conf, shared / "cache")
    assert num_calls(stub) == 1
    assert {k: v.to("S/m").magnitude for k, v in second.items()} == pytest.approx(STUB)

    if comm.rank == 0:
        (call,) = stub.calls
        # the side of the squares of a structured triangle mesh with the mesh's mean edge
        # length, in mm (the geometry is in cm), to the 12 significant digits of the cache key
        side = square_edge_mean(4) / ((2 + math.sqrt(2)) / 3)
        assert call["dx"] == pytest.approx(10 * side, rel=1e-11)
        assert call["dx"] == pytest.approx(2.5, rel=0.03)  # the unit square's 0.25 cm squares
        assert call["dt"] == pytest.approx(0.1)
        assert call["targets"][0].to("mm/ms").magnitude == pytest.approx(0.6)
        assert call["targets"][1].to("mm/ms").magnitude == pytest.approx(0.3)
        assert call["rtol"] == 0.02
        assert call["C_m"].to("uF/cm**2").magnitude == pytest.approx(1.0)
        g = call["conductivities"]
        assert g["g_il"].to("S/m").magnitude == pytest.approx(0.17)  # the Niederer start
        assert g["chi"].to("1/cm").magnitude == pytest.approx(1400.0)
        # the base parameters and the model's default states, the numpy step
        assert call["init_states"] == pytest.approx([0.0, 1.0])
        assert call["parameters"] == pytest.approx(defaults(conf))
        assert call["v_index"] == 0
        assert call["comm"] is MPI.COMM_SELF


def test_calibration_key(shared, stub):
    comm = MPI.COMM_WORLD
    cache = shared / "cache"
    base = write_cfg(shared / "base")
    calibrate(base, cache)
    calibrate(base, cache)
    assert num_calls(stub) == 1  # the same twice hits

    other_ode = MITCHELL_SCHAEFFER_ODE.replace("tau_in = 0.3", "tau_in = 0.31")
    variants = {
        "longitudinal": write_cfg(shared / "l", calibrate={**CALIBRATE, "longitudinal": 0.7}),
        "transverse": write_cfg(shared / "t", calibrate={**CALIBRATE, "transverse": 0.25}),
        "start": write_cfg(shared / "s", calibrate={**CALIBRATE, "start": "Bishop"}),
        "rtol": write_cfg(shared / "r", calibrate={**CALIBRATE, "rtol": 0.01}),
        "dx": write_cfg(shared / "dx", geometry={"dx": 0.2}),
        "ode": write_cfg(shared / "ode", ode=other_ode),
        "dt": write_cfg(shared / "dt", solver={"dt": "0.05 ms", "end_time": "0.3 ms"}),
        "C_m": write_cfg(shared / "cm", ep={"C_m": "2 uF/cm**2"}),
        "chi": write_cfg(shared / "chi", ep={"chi": "1000 cm**-1"}),
    }
    for n, (name, conf) in enumerate(variants.items(), start=2):
        calibrate(conf, cache)
        assert num_calls(stub) == n, f"a change of {name} hit the cache"
    files = list((cache / "calibration").glob("*.json"))
    assert len(files) == len(variants) + 1
    if comm.rank == 0:
        assert {c["conductivities"]["g_il"].to("S/m").magnitude for c in stub.calls} == {
            0.17,
            0.34,
        }


def test_a_normal_target_calibrates_orthotropic_conductivities(shared, stub):
    """calibrate.normal reaches beat as target_normal, keys its own cache entry, and the
    result carries the sheet normal's pair; without it beat is called as before."""
    cache = shared / "cache"
    plain = calibrate(write_cfg(shared / "plain"), cache)
    normal = calibrate(
        write_cfg(shared / "normal", calibrate={**CALIBRATE, "normal": "0.17 mm/ms"}),
        cache,
    )
    assert num_calls(stub) == 2
    assert "g_in" not in plain
    assert normal["g_in"].to("S/m").magnitude == pytest.approx(STUB_NORMAL["g_in"])
    assert normal["g_en"].to("S/m").magnitude == pytest.approx(STUB_NORMAL["g_en"])
    if MPI.COMM_WORLD.rank == 0:
        assert stub.calls[0]["target_normal"] is None
        assert stub.calls[1]["target_normal"].to("mm/ms").magnitude == pytest.approx(0.17)


def test_region_parameters_calibrate_at_the_base_values(shared, stub):
    """A region's override is left out; a plain parameter takes its value."""
    comm = MPI.COMM_WORLD
    conf = write_cfg(
        shared / "a",
        cell={
            "parameters": {"tau_out": 5.0},
            "layers": {"source": "rule", "endo_markers": ["X0"], "epi_marker": "X1"},
            "regions": {"endo": {"parameters": {"tau_close": 50.0}}},
        },
    )
    # the calibration reads only the cell model's module, step and v index
    plain = conf.cell.model_copy(update={"parameters": {}})
    calibrate(conf, shared / "cache", cell_conf=plain)
    if comm.rank == 0:
        assert stub.calls[0]["parameters"] == pytest.approx(defaults(conf, tau_out=5.0))
        assert stub.calls[0]["parameters"] != pytest.approx(defaults(conf))


def test_a_corrupt_cache_file_is_recomputed(shared, stub):
    conf = write_cfg(shared / "a")
    calibrate(conf, shared / "cache")
    comm = MPI.COMM_WORLD
    if comm.rank == 0:
        (path,) = (shared / "cache" / "calibration").glob("*.json")
        path.write_text("{not json")
    comm.barrier()
    calibrate(conf, shared / "cache")
    assert num_calls(stub) == 2


def test_a_failing_calibration_raises_on_every_rank(shared, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("the slab did not conduct")

    monkeypatch.setattr(cv, "calibrate_conductivities", boom)
    conf = write_cfg(shared / "a")
    with pytest.raises(RuntimeError, match="did not conduct") as info:
        calibrate(conf, shared / "cache")
    if MPI.COMM_WORLD.rank == 0:  # rank 0 keeps its traceback
        assert isinstance(info.value.__cause__, RuntimeError)


def test_velocities_missing_their_targets_warn(shared, stub, monkeypatch, caplog):
    def slow(*args, **kwargs):
        result = stub(*args, **kwargs)
        result.velocities = {"longitudinal": 0.5, "transverse": 0.3}
        return result

    monkeypatch.setattr(cv, "calibrate_conductivities", slow)
    conf = write_cfg(shared / "a")
    with caplog.at_level("WARNING", logger="beat.cli.calibration"):
        calibrate(conf, shared / "cache")
    if MPI.COMM_WORLD.rank == 0:
        assert "longitudinal 0.5 mm/ms (target 0.6)" in caplog.text
        assert "transverse" not in caplog.text


@pytest.mark.parametrize(
    "extra",
    [{"sigma_il": "0.2 S/m"}, {"preset": "Bishop"}],
    ids=["sigma", "preset"],
)
def test_calibrate_with_explicit_sigmas_is_refused(shared, extra):
    comm = MPI.COMM_WORLD
    folder = shared / "a"
    path = folder / "config.toml"
    if comm.rank == 0:
        data = minimal_config_dict(folder, ep={"conductivity": {"calibrate": CALIBRATE, **extra}})
        path.write_text(toml.dumps(data))
    comm.barrier()
    with pytest.raises(ConfigError, match="calibrate"):
        load_config(path, environ={})


def test_calibrated_values_are_not_resolved(shared):
    conf = write_cfg(shared / "a")
    with pytest.raises(ConfigError, match="calibrate"):
        conf.ep.conductivity.resolved()


def test_calibrate_is_physics(shared):
    conf = write_cfg(shared / "a")
    other = write_cfg(shared / "b", calibrate={**CALIBRATE, "rtol": 0.01})
    assert physics_hash(conf) != physics_hash(other)


def test_calibrated_conductivities_reach_the_pde(shared, stub, monkeypatch):
    import beat.cli.runner as runner
    from beat.cli.geometry import build_conductivity
    from beat.cli.runner import build_simulation, run
    from beat.conductivities import get_harmonic_mean_conductivity

    comm = MPI.COMM_WORLD
    conf = write_cfg(shared / "a")
    seen = {}
    build_pde = runner.build_pde

    def spy(solver, mesh, time, M, *args, **kwargs):
        seen["M"] = M
        return build_pde(solver, mesh, time, M, *args, **kwargs)

    monkeypatch.setattr(runner, "build_pde", spy)
    sim = build_simulation(conf, comm)
    expected, _ = get_harmonic_mean_conductivity(
        conf.ep.chi,
        **{k: v * ureg("S/m") for k, v in STUB.items()},
    )
    assert seen["M"] == pytest.approx(float(expected))
    g = {k: v * ureg("S/m") for k, v in STUB.items()}
    assert build_conductivity(conf.ep, sim.geo, conf.geometry.fibers, g) == pytest.approx(
        float(expected),
    )

    out = run(conf)
    assert recorded_conductivities(out) == pytest.approx(STUB)
    assert "conductivity" not in json.loads((out / "run.json").read_text())
    assert num_calls(stub) == 1  # the run hit the cache build_simulation wrote

    # --overwrite leaves the cache alone
    run(conf, overwrite=True)
    assert num_calls(stub) == 1
    assert len(list((out / "calibration").glob("*.json"))) == 1


def recorded_conductivities(folder) -> dict[str, float]:
    """The calibrated conductivities (S/m) the run wrote into results.h5's attributes."""
    import io4dolfinx

    attrs = io4dolfinx.read_attributes(
        folder / "results.h5",
        MPI.COMM_WORLD,
        "conductivity",
        backend="h5py",
    )
    return {k: float(np.ravel(v)[0]) for k, v in attrs.items()}


def test_a_calibrated_restart_without_its_results_file_finishes(shared, stub):
    """A restart writes the attributes into a fresh results.h5, which holds no `v` yet."""
    from beat.cli.runner import run

    comm = MPI.COMM_WORLD
    conf = write_cfg(shared / "a")
    out = run(conf)
    if comm.rank == 0:
        (out / "results.h5").unlink()
    comm.barrier()
    run(conf, restart=True)
    assert json.loads((out / "run.json").read_text())["status"] == "finished"
    assert recorded_conductivities(out) == pytest.approx(STUB)


def files_in(folder) -> dict[str, bytes]:
    MPI.COMM_WORLD.barrier()
    found = {str(p.relative_to(folder)): p.read_bytes() for p in folder.rglob("*") if p.is_file()}
    MPI.COMM_WORLD.barrier()
    return found


@pytest.mark.parametrize(("change", "refused"), [(1e-5, True), (1e-7, False)])
def test_a_restart_with_other_calibrated_conductivities_is_refused(
    shared,
    stub,
    monkeypatch,
    change,
    refused,
):
    """An older beat calibrated with the cells' own stimulus on: the same physics hash, other
    conductivities."""
    from beat.cli.runner import run

    conf = write_cfg(shared / "a")
    out = run(conf)
    if MPI.COMM_WORLD.rank == 0:
        for path in (out / "calibration").glob("*.json"):
            record = json.loads(path.read_text())
            record["conductivities"]["g_et"] *= 1 + change
            path.write_text(json.dumps(record))
    before = files_in(out)
    conf.solver.end_time = ureg.Quantity(0.4, "ms")
    if not refused:
        run(conf, restart=True)
        return
    message = r"Cannot restart.*calibrated differently.*g_et 0\.29 .*start the run again"
    with pytest.raises(ConfigError, match=message):
        run(conf, restart=True)
    assert files_in(out) == before


def _post_run(shared, monkeypatch):
    """A calibrated run with an ECG; afterwards any calibration raises."""
    from beat.cli import calibration
    from beat.cli.runner import run

    conf = write_cfg(shared / "a", postprocess={"ecg": {"electrodes": {"A": [2.0, 0.5]}}})
    run(conf)

    def never(*args, **kwargs):
        raise AssertionError("beat post calibrated")

    monkeypatch.setattr(cv, "calibrate_conductivities", never)
    monkeypatch.setattr(calibration, "calibrated_conductivities", never)
    return conf


def _ecg_conductivity(conf, monkeypatch):
    import beat.cli.postprocess as post

    seen = {}

    def spy(**kwargs):
        seen.update(kwargs)
        return object()

    monkeypatch.setattr(post, "ECGRecovery", spy)
    monkeypatch.setattr(post, "ElectrodePotentials", lambda recovery, points: None)
    geo = build_geometry(conf.geometry, MPI.COMM_WORLD)
    V = dolfinx.fem.functionspace(geo.mesh, ("Lagrange", 1))
    post._ecg_setup(conf, geo, dolfinx.fem.Function(V))
    return seen["M"]


def test_post_ecg_uses_the_conductivities_in_the_results_file(shared, stub, monkeypatch):
    import io4dolfinx

    from beat.conductivities import get_harmonic_mean_conductivity

    comm = MPI.COMM_WORLD
    conf = _post_run(shared, monkeypatch)
    # results.h5's attributes are what post reads: change them, and post follows
    changed = {k: np.array([v]) for k, v in {**STUB, "g_il": 0.5}.items()}
    path = conf.output.folder / "results.h5"
    io4dolfinx.write_attributes(path, comm, "conductivity", changed, backend="h5py")
    expected, _ = get_harmonic_mean_conductivity(
        conf.ep.chi,
        **{k: v * ureg("S/m") for k, v in {**STUB, "g_il": 0.5}.items()},
    )
    M = _ecg_conductivity(conf, monkeypatch)
    assert M == pytest.approx(float(expected))
    assert np.isfinite(M)


def test_post_refuses_a_results_file_without_the_conductivities(shared, stub, monkeypatch):
    import h5py  # type: ignore[import-untyped]

    comm = MPI.COMM_WORLD
    conf = _post_run(shared, monkeypatch)
    if comm.rank == 0:
        with h5py.File(conf.output.folder / "results.h5", "a") as f:
            del f["conductivity"]
    comm.barrier()
    with pytest.raises(ConfigError, match="not recorded in .*results.h5.*beat run"):
        _ecg_conductivity(conf, monkeypatch)


BOX = {"type": "box_slab", "lx": 1.0, "ly": 1.0, "lz": 1.0, "dx": 0.5}


@pytest.mark.parametrize(
    "folder, over, expected",
    [
        ("default", {}, None),
        ("lumped", {"solver": {"pde": {"lump_mass": True}}}, "solver.pde.lump_mass = true"),
    ],
)
def test_numerics_unlike_the_slab_are_warned_about(shared, stub, caplog, folder, over, expected):
    """The slab is 3-D, Strang, theta = 0.5 and a consistent mass: a run that differs is told."""
    caplog.set_level(logging.WARNING, logger="beat.cli.calibration")
    conf = write_cfg(shared / folder, geometry=BOX, activation=None, **over)
    calibrate(conf, shared / folder / "cache")
    warned = "numerics unlike" in caplog.text
    if MPI.COMM_WORLD.rank != 0 or expected is None:  # rank 0 alone warns
        assert not warned
    else:
        assert warned and expected in caplog.text


def test_numerics_differences_are_each_named(shared):
    from beat.cli.calibration import numerics_differences

    conf = write_cfg(shared, solver={"splitting": "godunov", "pde": {"theta": 1.0}})
    found = numerics_differences(conf, tdim=2)
    assert any("solver.splitting = 'godunov'" in d for d in found)
    assert any("solver.pde.theta = 1" in d for d in found)
    assert any("2-D mesh" in d for d in found)
    assert numerics_differences(write_cfg(shared / "b", geometry=BOX, activation=None), 3) == []


# --- the cells' own stimulus --------------------------------------------------------------

TOR_ORD = (TEMPLATES_DIR / "slab" / "ToRORd_dynCl_endo.ode").read_text()
#: Mitchell-Schaeffer with a stimulus of its own, by ten Tusscher's names
STIMULATED = MITCHELL_SCHAEFFER_ODE.replace(
    "v_gate = 0.13",
    "v_gate = 0.13, stim_start = 0.0, stim_period = 100.0, stim_duration = 0.5, "
    "stim_amplitude = 1.0",
).replace("- v / tau_out", "- v / tau_out + stim_amplitude * Ge(stim_duration, time)")


def test_the_slab_runs_without_the_cells_own_stimulus(shared, stub):
    """It would fire the whole slab at once. A config that turns it off keeps its calibration:
    its key holds the parameters as they are."""
    off = {"tau_out": 5.0, "stim_amplitude": 0.0}
    quiet = write_cfg(shared / "off", ode=STIMULATED, cell={"parameters": off})
    noisy = write_cfg(shared / "on", ode=STIMULATED, cell={"parameters": {"tau_out": 5.0}})
    # the model's default is on
    assert not np.array_equal(defaults(noisy), defaults(noisy, stim_amplitude=0.0))
    for conf in (quiet, noisy):
        calibrate(conf, shared / "cache")
    MPI.COMM_WORLD.barrier()
    (path,) = (shared / "cache" / "calibration").glob("*.json")  # the second reads the first's
    key = json.loads(path.read_text())["key"]
    assert key["parameters"] == defaults(quiet, **off).tolist()
    if MPI.COMM_WORLD.rank == 0:
        assert stub.calls[0]["parameters"].tolist() == key["parameters"]


@pytest.mark.parametrize(
    ("folder", "over", "expected"),
    [
        ("none", {"activation": None}, True),
        (
            "prescribed",
            {"activation": {"method": "prescribed", "times": "t_a", "start_parameter": "s"}},
            True,
        ),
        ("stimulus", {}, False),  # the PDE's: the cells' own is not in use
        ("known", {"activation": None, "ode": STIMULATED}, False),
    ],
)
def test_an_unknown_stimulus_is_warned_about(shared, stub, caplog, folder, over, expected):
    caplog.set_level(logging.WARNING, logger="beat.cli.calibration")
    conf = write_cfg(shared / folder, **over)
    calibrate(conf, shared / folder / "cache")
    warned = "stimulus of its own" in caplog.text
    assert warned == (expected and MPI.COMM_WORLD.rank == 0)


@pytest.mark.usefixtures("shared_cell_models")
def test_calibration_with_the_cells_stimulus_on_is_that_with_it_off(shared):
    """ToR-ORd's is on by default, at t = 0. A real calibration, on a coarse slab."""
    found = []
    for name, parameters in (("on", {}), ("off", {"i_Stim_Amplitude": 0.0})):
        conf = write_cfg(
            shared / name,
            calibrate={"longitudinal": 0.5, "transverse": 0.3, "rtol": 0.2},
            ode=TOR_ORD,
            geometry=BOX,
            activation=None,
            cell={"parameters": parameters, "scheme": "rush_larsen_2"},
        )
        found.append(calibrate(conf, shared / name / "cache"))
    on, off = ({k: g.to("S/m").magnitude for k, g in values.items()} for values in found)
    assert on == off
    assert 0.05 < on["g_il"] < 0.5
