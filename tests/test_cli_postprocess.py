import csv
import json
import logging
import signal

from mpi4py import MPI

import numpy as np
import pytest
import toml
from cli_helpers import minimal_config_dict

from beat.cli.config import ConfigError, ECGConfig
from beat.cli.overrides import load_config
from beat.cli.postprocess import run_post
from beat.cli.runner import IO_BACKEND, run
from beat.ecg import twelve_lead
from beat.units import ureg


class _TimedOut(Exception):
    pass


def _run_with_timeout(fn, *args, seconds=60, **kwargs):
    """Run ``fn`` under a hard wall-clock timeout.

    A real MPI deadlock (one rank waiting forever in a collective the others never enter)
    would otherwise hang the whole test run; this turns it into a clear per-rank failure
    instead. POSIX-only (``SIGALRM``), which is fine for the Linux CI/test environment.
    """

    def _on_alarm(signum, frame):
        raise _TimedOut(f"{fn.__name__} did not return within {seconds}s (possible MPI deadlock)")

    previous = signal.signal(signal.SIGALRM, _on_alarm)
    signal.alarm(seconds)
    try:
        return fn(*args, **kwargs)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def _run_config(tmp_path, postprocess, **over):
    """``beat run`` of the minimal config with this ``[postprocess]``; its loaded config."""
    tmp_path = MPI.COMM_WORLD.bcast(tmp_path, root=0)
    data = minimal_config_dict(tmp_path, postprocess=postprocess, **over)
    path = tmp_path / "config.toml"
    if MPI.COMM_WORLD.rank == 0:
        path.write_text(toml.dumps(data))
    MPI.COMM_WORLD.barrier()
    conf = load_config(path, environ={})
    run(conf)
    return conf


@pytest.fixture
def finished(tmp_path):
    return _run_config(
        tmp_path,
        postprocess={
            "points": {"P1": [0.5, 0.5], "far": [10.0, 10.0]},
            "activation_threshold": 0.5,
        },
    )


@pytest.mark.postprocess
def test_post_writes_vtx_and_activation(finished):
    run_post(finished, MPI.COMM_WORLD)
    post = finished.output.folder / "post"
    assert (post / "v.bp").exists()
    assert (post / "activation_time.bp").exists()
    data = json.loads((post / "activation_times.json").read_text())
    assert data["far"] is None
    assert "P1" in data


@pytest.mark.postprocess
def test_post_without_vtx(finished):
    finished.postprocess.vtx = False
    run_post(finished, MPI.COMM_WORLD)
    assert not (finished.output.folder / "post" / "v.bp").exists()


# --- the pseudo-ECG ([postprocess.ecg]) ----------------------------------------------------
# The fixture's run is the unit square in mm. E1, E2 and RL lie outside it.
_ELECTRODES = {"E1": [2.0, 0.5], "E2": [-1.0, 0.5], "RL": [0.5, 3.0]}
_TWELVE_LEAD_NAMES = ("LA", "RA", "LL", "RL", *(f"V{i}" for i in range(1, 7)))


def _circle(radius: float = 3.0, centre=(0.5, 0.5)) -> dict[str, list[float]]:
    """Ten electrodes on a circle about the tissue, named for the twelve leads (plus RL)."""
    angles = 2 * np.pi * np.arange(len(_TWELVE_LEAD_NAMES)) / len(_TWELVE_LEAD_NAMES)
    return {
        name: [float(centre[0] + radius * np.cos(a)), float(centre[1] + radius * np.sin(a))]
        for name, a in zip(_TWELVE_LEAD_NAMES, angles)
    }


def _read_csv(path) -> tuple[list[str], list[list[float]]]:
    with path.open(newline="") as f:
        rows = list(csv.reader(f))
    return rows[0], [[float(x) for x in row] for row in rows[1:]]


def _post_ecg(conf, **ecg) -> tuple[list[str], list[list[float]]]:
    conf.postprocess.ecg = ECGConfig(**ecg)
    run_post(conf, MPI.COMM_WORLD)
    return _read_csv(conf.output.folder / "post" / "ecg.csv")


def _expected_potentials(conf, electrodes) -> list[list[float]]:
    """ElectrodePotentials on the saved v, set up by hand (gate E5)."""
    import dolfinx
    import io4dolfinx

    from beat.cli.geometry import build_conductivity, build_geometry
    from beat.cli.runner import RESULTS, result_steps
    from beat.ecg import ECGRecovery, ElectrodePotentials

    geo = build_geometry(conf.geometry, MPI.COMM_WORLD)
    v = dolfinx.fem.Function(dolfinx.fem.functionspace(geo.mesh, ("Lagrange", 1)), name="v")
    recovery = ECGRecovery(
        v=v,
        sigma_b=1.0,
        C_m=conf.ep.C_m.to(f"uF/{conf.geometry.unit}**2").magnitude,
        M=build_conductivity(conf.ep, geo, conf.geometry.fibers),
    )
    probe = ElectrodePotentials(recovery, electrodes)
    path = conf.output.folder / RESULTS
    rows = []
    for t, mesh in result_steps(conf.output.folder, MPI.COMM_WORLD):
        io4dolfinx.read_function(path, v, time=t, name="v", backend=IO_BACKEND, mesh_name=mesh)
        rows.append([float(t), *probe().values()])
    return rows


@pytest.mark.postprocess
def test_post_without_ecg_writes_no_ecg_files(finished):
    run_post(finished, MPI.COMM_WORLD)
    post = finished.output.folder / "post"
    assert (post / "activation_time.bp").exists()
    assert not list(post.glob("ecg*.csv"))
    assert not list(post.glob("ecg*.png"))


@pytest.mark.postprocess
def test_post_ecg_csv(finished, monkeypatch):
    import beat.cli.postprocess as postprocess

    writes: list[str] = []
    write_csv = postprocess._write_csv
    monkeypatch.setattr(
        postprocess,
        "_write_csv",
        lambda path, *args: (writes.append(path.name), write_csv(path, *args)),
    )

    header, rows = _post_ecg(finished, electrodes=_ELECTRODES)
    post = finished.output.folder / "post"
    assert header == ["time", "E1", "E2", "RL"]
    assert len(rows) == 4  # 4 unique saved times
    assert np.isfinite(rows).all()
    assert rows == _expected_potentials(finished, _ELECTRODES)
    assert not (post / "ecg_leads.csv").exists()
    # Written once, on one rank.
    assert sum(MPI.COMM_WORLD.allgather(writes), []) == ["ecg.csv"]


@pytest.mark.postprocess
def test_post_ecg_of_a_run_without_a_pde(tmp_path):
    """No PDE used the conductivities of the run: the ECG takes them from the config."""
    recipe = MPI.COMM_WORLD.bcast(tmp_path, root=0) / "eikonal.toml"
    if MPI.COMM_WORLD.rank == 0:
        edge = {"type": "box", "min": [0.0, 0.0], "max": [0.25, 1.0]}
        table = {"velocity": {"fibre": "0.6 mm/ms"}}
        recipe.write_text(toml.dumps({"source": [edge], "eikonal": table}))
    MPI.COMM_WORLD.barrier()
    foot = {"A": 0.01, "tau_F": "0.1 ms", "V_th": 0.5, "duration": "1 ms"}
    conf = _run_config(
        tmp_path,
        postprocess={},
        activation={"file": str(recipe), "method": "eikonal", "foot": foot},
        solver={"dt": "0.1 ms", "end_time": "1 ms", "pde": {"type": "none"}},
    )
    header, rows = _post_ecg(conf, electrodes=_ELECTRODES)
    assert header == ["time", "E1", "E2", "RL"]
    assert len(rows) == 11
    np.testing.assert_allclose(rows, _expected_potentials(conf, _ELECTRODES), rtol=1e-12)
    assert np.abs(rows[-1][1:]).max() > 0  # the wave is on its way


@pytest.mark.postprocess
def test_post_ecg_unit(finished):
    """The same electrodes given in cm give the same ecg.csv as in mm (the geometry's unit)."""
    post = finished.output.folder / "post"
    _post_ecg(finished, electrodes=_ELECTRODES)
    in_mm = (post / "ecg.csv").read_bytes()

    in_cm = {name: [x / 10 for x in pos] for name, pos in _ELECTRODES.items()}
    assert all(y * 10 == x for name in in_cm for x, y in zip(_ELECTRODES[name], in_cm[name]))
    _post_ecg(finished, electrodes=in_cm, unit="cm")
    if ureg.Quantity(1, "cm").to("mm").magnitude == 10.0:
        assert (post / "ecg.csv").read_bytes() == in_mm
    else:  # pragma: no cover - pint's factor not exactly 10: compare to round-off instead
        np.testing.assert_allclose(
            _read_csv(post / "ecg.csv")[1],
            [[float(x) for x in row.split(b",")] for row in in_mm.splitlines()[1:]],
            rtol=1e-14,
        )


@pytest.mark.postprocess
def test_post_ecg_from_the_run_config_without_restart_json(tmp_path):
    """A run whose config has [postprocess.ecg], stopped before its first checkpoint: beat post
    checks the physics against config.resolved.toml, which holds the section with its defaults
    (reference = "potential" beside leads = "none"), and loads it back."""
    conf = _run_config(tmp_path, postprocess={"ecg": {"electrodes": _ELECTRODES}})
    resolved = toml.loads((conf.output.folder / "config.resolved.toml").read_text())
    assert resolved["postprocess"]["ecg"]["reference"] == "potential"
    if MPI.COMM_WORLD.rank == 0:
        (conf.output.folder / "restart.json").unlink()
    MPI.COMM_WORLD.barrier()
    run_post(conf, MPI.COMM_WORLD)
    header, rows = _read_csv(conf.output.folder / "post" / "ecg.csv")
    assert header == ["time", *_ELECTRODES]
    assert rows == _expected_potentials(conf, _ELECTRODES)


@pytest.mark.postprocess
def test_post_ecg_sigma_b(finished):
    """postprocess.ecg.sigma_b reaches the recovery: the potential is 1/(4 pi sigma_b) times an
    integral that does not depend on it, so sigma_b = 2 halves ecg.csv. The generated code
    folds the factor into the integrand, which can move the last bit, hence rtol."""
    _, default = _post_ecg(finished, electrodes=_ELECTRODES)
    _, halved = _post_ecg(finished, electrodes=_ELECTRODES, sigma_b=2.0)
    a, b = np.asarray(default), np.asarray(halved)
    assert np.any(a[:, 1:] != 0.0)
    assert (b[:, 0] == a[:, 0]).all()
    np.testing.assert_allclose(b[:, 1:], a[:, 1:] / 2, rtol=1e-14, atol=0.0)


@pytest.mark.postprocess
def test_post_twelve_lead_potential(finished):
    electrodes = _circle()
    header, rows = _post_ecg(finished, electrodes=electrodes, leads="twelve-lead")
    assert header == ["time", *electrodes]  # RL too, though no lead uses it (Review Focus 3)
    assert "RL" in header

    system = twelve_lead()
    lead_header, lead_rows = _read_csv(finished.output.folder / "post" / "ecg_leads.csv")
    assert lead_header == ["time", *system.names]
    assert len(lead_rows) == len(rows)
    for row, lead_row in zip(rows, lead_rows):
        assert lead_row[0] == row[0]
        leads = system.leads(dict(zip(header[1:], row[1:])))
        assert lead_row[1:] == [leads[name] for name in system.names]


@pytest.mark.postprocess
@pytest.mark.parametrize("unit", [None, "cm"])
def test_post_twelve_lead_position(finished, unit):
    """Under reference = "position", ecg_leads.csv is ``twelve_lead("position").leads`` of the
    potentials at the given electrodes and at the derived points, which are placed from the
    positions once they are in the geometry's unit (gate E5). Same computation path, so ==."""
    geometry_unit = finished.geometry.unit
    scale = float(ureg.Quantity(1, unit or geometry_unit).to(geometry_unit).magnitude)
    electrodes = {name: [x / scale for x in pos] for name, pos in _circle().items()}
    header, rows = _post_ecg(
        finished,
        electrodes=electrodes,
        unit=unit,
        leads="twelve-lead",
        reference="position",
    )
    system = twelve_lead("position")
    points = system.points(
        {name: np.asarray(pos, dtype=float) * scale for name, pos in electrodes.items()},
    )
    assert set(system.derived) <= set(points)
    expected = _expected_potentials(finished, points)

    # ecg.csv: the given electrodes only, no derived points.
    assert header == ["time", *electrodes]
    assert rows == [row[: 1 + len(electrodes)] for row in expected]

    names, position = _read_csv(finished.output.folder / "post" / "ecg_leads.csv")
    assert names == ["time", *system.names]
    assert len(position) == len(expected)
    for lead_row, row in zip(position, expected):
        assert lead_row[0] == row[0]
        leads = system.leads(dict(zip(points, row[1:])))
        assert lead_row[1:] == [leads[name] for name in system.names]


@pytest.mark.postprocess
def test_post_without_leads_removes_stale_lead_files(finished):
    """A rerun with leads = "none" deletes an earlier run's ecg_leads.*, which were computed
    from other electrodes; a rerun without [postprocess.ecg] touches no ecg* file (R6)."""
    post = finished.output.folder / "post"
    _post_ecg(finished, electrodes=_circle(), leads="twelve-lead")
    assert (post / "ecg_leads.csv").exists()
    with open(post / "ecg_leads.png", "ab"):  # whether or not matplotlib drew it
        pass

    _post_ecg(finished, electrodes=_ELECTRODES)
    assert not (post / "ecg_leads.csv").exists()
    assert not (post / "ecg_leads.png").exists()

    files = sorted(post.glob("ecg*"))
    assert post / "ecg.csv" in files
    before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in files}
    MPI.COMM_WORLD.barrier()  # every rank has read them before anyone reruns
    finished.postprocess.ecg = None
    run_post(finished, MPI.COMM_WORLD)
    assert sorted(post.glob("ecg*")) == files
    assert {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in files} == before


@pytest.mark.postprocess
def test_post_ecg_wrong_dimension(finished):
    finished.postprocess.ecg = ECGConfig(electrodes={**_ELECTRODES, "Z3": [2.0, 0.5, 0.0]})
    with pytest.raises(ConfigError, match="Z3"):
        run_post(finished, MPI.COMM_WORLD)
    assert not (finished.output.folder / "post" / "ecg.csv").exists()


@pytest.mark.postprocess
def test_post_twelve_lead_missing_electrode(finished):
    electrodes = _circle()
    del electrodes["V6"]
    finished.postprocess.ecg = ECGConfig(electrodes=electrodes, leads="twelve-lead")
    with pytest.raises(ConfigError, match="V6"):
        run_post(finished, MPI.COMM_WORLD)
    assert not (finished.output.folder / "post" / "ecg.csv").exists()


@pytest.mark.postprocess
def test_post_ecg_electrode_named_like_a_derived_point(finished):
    """Under reference = "position", WCT_pt is a derived point; an electrode of that name
    would be overwritten by it, and ecg.csv would hold the wrong potential under its name."""
    electrodes = {**_circle(), "WCT_pt": [2.0, 0.5]}
    finished.postprocess.ecg = ECGConfig(
        electrodes=electrodes,
        leads="twelve-lead",
        reference="position",
    )
    with pytest.raises(ConfigError, match="WCT_pt"):
        run_post(finished, MPI.COMM_WORLD)


@pytest.mark.postprocess
def test_post_warns_electrode_inside_mesh(finished, caplog):
    """An electrode inside the tissue gives a finite near-field value, with a warning naming
    it, logged once (on rank 0), not once per rank (Review Focus 1)."""
    caplog.set_level(logging.WARNING, logger="beat.cli.postprocess")
    # On two ranks, each corner lies in one rank's cells only, so rank 0 can name both only
    # through the reduction over ranks.
    inside = {"E_centre": [0.5, 0.5], "E_corner_a": [0.05, 0.95], "E_corner_b": [0.95, 0.05]}
    header, rows = _post_ecg(finished, electrodes={**inside, **_ELECTRODES})
    warnings = [
        r.getMessage()
        for r in caplog.records
        if r.levelno == logging.WARNING and "E_centre" in r.getMessage()
    ]
    assert len(warnings) == (1 if MPI.COMM_WORLD.rank == 0 else 0)
    assert all(name in w for w in warnings for name in inside)
    assert all(name not in w for w in warnings for name in _ELECTRODES)
    for name in inside:
        column = header.index(name)
        assert np.isfinite([row[column] for row in rows]).all(), name


@pytest.mark.postprocess
def test_post_gif_render_failure_does_not_hang(finished, monkeypatch):
    """A rendering failure on rank 0 (e.g. off-screen rendering on a headless node) must not
    leave rank 0 skipping a collective ``io4dolfinx.read_function`` call that the other ranks
    still enter - see ``beat.cli.postprocess._rank0_guarded``. Simulated here by making
    ``pyvista.Plotter.screenshot`` raise on rank 0 only; every rank must still return from
    ``run_post`` (no hang, no propagated exception), and the non-visualization outputs must
    still be written.
    """
    pyvista = pytest.importorskip("pyvista")

    finished.postprocess.make_gif = True
    comm = MPI.COMM_WORLD

    def boom(self, *args, **kwargs):
        if comm.rank == 0:
            raise RuntimeError("simulated headless rendering failure")
        return None  # pragma: no cover - never reached, screenshot is only called on rank 0

    monkeypatch.setattr(pyvista.Plotter, "screenshot", boom)

    _run_with_timeout(run_post, finished, comm, seconds=60)

    post = finished.output.folder / "post"
    assert (post / "activation_time.bp").exists()
    assert (post / "activation_times.json").exists()
    assert (post / "v.bp").exists()
    assert not (post / "voltage_final.png").exists()
    assert not (post / "voltage.gif").exists()


@pytest.mark.postprocess
def test_post_requires_prior_run(tmp_path):
    from beat.cli.config import Config, ConfigError

    conf = Config.model_validate(minimal_config_dict(tmp_path))
    with pytest.raises(ConfigError, match="beat run"):
        run_post(conf, MPI.COMM_WORLD)


@pytest.mark.postprocess
@pytest.mark.parametrize("fn", [run_post])
def test_post_rejects_config_changed_since_run(finished, fn):
    """beat post must refuse a config whose physics differ from the run that wrote
    results.h5 (e.g. an edited geometry), instead of crashing or silently mixing them."""
    from beat.cli.config import ConfigError

    changed = load_config(
        finished.output.folder.parent / "config.toml",
        environ={},
        sets=["geometry.dx=0.5"],
    )
    with pytest.raises(ConfigError, match="config.resolved.toml"):
        fn(changed, MPI.COMM_WORLD)
    # Without restart.json (run killed before its first checkpoint) the check takes the hash of
    # run.json.
    if MPI.COMM_WORLD.rank == 0:
        (finished.output.folder / "restart.json").unlink()
    MPI.COMM_WORLD.barrier()
    with pytest.raises(ConfigError, match="config.resolved.toml"):
        fn(changed, MPI.COMM_WORLD)
    fn(finished, MPI.COMM_WORLD)  # the unchanged config still works


@pytest.mark.postprocess
def test_post_without_restart_json_ignores_the_resolved_postprocess(finished):
    """beat 0.7.x wrote its default ``[postprocess] sigma_b = 1.0`` into config.resolved.toml,
    and no hash into run.json.
    Without restart.json, beat post checks the physics against that file, whose [postprocess]
    is outside the physics hash and is not read; the physics are still checked."""
    folder = finished.output.folder
    if MPI.COMM_WORLD.rank == 0:
        resolved = folder / "config.resolved.toml"
        data = toml.loads(resolved.read_text())
        data["postprocess"]["sigma_b"] = 1.0
        resolved.write_text(toml.dumps(data))
        (folder / "restart.json").unlink()
        record = json.loads((folder / "run.json").read_text())
        del record["physics_hash"]
        (folder / "run.json").write_text(json.dumps(record))
    MPI.COMM_WORLD.barrier()
    run_post(finished, MPI.COMM_WORLD)
    assert (folder / "post" / "activation_time.bp").exists()

    changed = load_config(folder.parent / "config.toml", environ={}, sets=["geometry.dx=0.5"])
    with pytest.raises(ConfigError, match="config.resolved.toml"):
        run_post(changed, MPI.COMM_WORLD)


@pytest.mark.postprocess
def test_post_without_a_checkpoint_sees_an_edited_recipe(finished):
    """config.resolved.toml names the recipe, whose edit it cannot show; run.json's hash does."""
    folder = finished.output.folder
    if MPI.COMM_WORLD.rank == 0:
        (folder / "restart.json").unlink()
        moved = {"type": "box", "min": [0.0, 0.0], "max": [0.6, 0.6]}
        finished.activation.file.write_text(toml.dumps({"source": [moved]}))
    MPI.COMM_WORLD.barrier()
    with pytest.raises(ConfigError, match="physics settings differ"):
        run_post(finished, MPI.COMM_WORLD)


@pytest.mark.postprocess
def test_visualize_warns_previews_are_rank0_partition_only(finished, caplog):
    pytest.importorskip("pyvista")
    import dolfinx

    from beat.cli.geometry import build_geometry
    from beat.cli.postprocess import _visualize
    from beat.cli.runner import RESULTS, result_steps

    class _TwoRanks:  # pretend to run on 2 ranks: only size is consulted for the warning
        size = 2
        rank = MPI.COMM_WORLD.rank

        def bcast(self, obj, root=0):
            return MPI.COMM_WORLD.bcast(obj, root=root)

    geo = build_geometry(finished.geometry, MPI.COMM_WORLD)
    V = dolfinx.fem.functionspace(geo.mesh, ("Lagrange", 1))
    v, tact = dolfinx.fem.Function(V), dolfinx.fem.Function(V)
    path = finished.output.folder / RESULTS
    post = finished.output.folder / "post"
    if MPI.COMM_WORLD.rank == 0:
        post.mkdir(exist_ok=True)
    MPI.COMM_WORLD.barrier()
    steps = result_steps(finished.output.folder, MPI.COMM_WORLD)
    _visualize(finished, v=v, tact=tact, path=path, steps=steps, post=post, comm=_TwoRanks())
    if MPI.COMM_WORLD.rank == 0:
        assert "only rank 0's" in caplog.text


@pytest.mark.postprocess
def test_post_reads_flat_restart_json(finished):
    """A restart.json written by beat 0.7.1/0.7.2 (flat) still passes the physics check."""
    if MPI.COMM_WORLD.rank == 0:
        path = finished.output.folder / "restart.json"
        flat = dict(json.loads(path.read_text())["ep"])
        flat.pop("functions")
        path.write_text(json.dumps(flat))
    MPI.COMM_WORLD.barrier()
    run_post(finished, MPI.COMM_WORLD)


@pytest.mark.postprocess
def test_post_of_a_beat_0_13_run_names_the_keys_to_add(tmp_path):
    from beat.cli.config import ConfigError

    tmp_path = MPI.COMM_WORLD.bcast(tmp_path, root=0)
    old = {
        "cell": {"scheme": "generalized_rush_larsen"},
        "solver": {"splitting": "godunov", "pde": {"linear_solver": "direct"}},
    }
    path = tmp_path / "config.toml"
    if MPI.COMM_WORLD.rank == 0:
        path.write_text(toml.dumps(minimal_config_dict(tmp_path, **old)))
    MPI.COMM_WORLD.barrier()
    run(load_config(path, environ={}))
    data = minimal_config_dict(tmp_path, **old)
    del data["cell"]["scheme"], data["solver"]["splitting"], data["solver"]["pde"]
    if MPI.COMM_WORLD.rank == 0:
        path.write_text(toml.dumps(data))
    MPI.COMM_WORLD.barrier()
    with pytest.raises(ConfigError, match="config.resolved.toml") as e:
        run_post(load_config(path, environ={}), MPI.COMM_WORLD)
    assert f"activation.file ({tmp_path / 'activation.toml'})" in str(e.value)
    assert 'scheme = "generalized_rush_larsen" under [cell]' in str(e.value)
    assert 'splitting = "godunov" under [solver]' in str(e.value)
    assert 'linear_solver = "direct" under [solver.pde]' in str(e.value)


@pytest.mark.postprocess
def test_post_reads_every_mesh_group_of_an_unmerged_restart(tmp_path, monkeypatch):
    """A restart killed before its end leaves results.h5 in several mesh groups (one per build of
    the mesh); post reads each saved time through its own group, so the ECG matches a run that
    was never restarted."""
    import beat.cli.runner as runner

    tmp_path = MPI.COMM_WORLD.bcast(tmp_path, root=0)
    _run_config(tmp_path / "b", postprocess={})
    if MPI.COMM_WORLD.rank == 0:
        data = minimal_config_dict(tmp_path / "a", solver={"dt": "0.1 ms", "end_time": "0.5 ms"})
        (tmp_path / "a" / "config.toml").write_text(toml.dumps(data))
    MPI.COMM_WORLD.barrier()
    continuous = load_config(tmp_path / "a" / "config.toml", environ={})
    restarted = load_config(
        tmp_path / "b" / "config.toml",
        environ={},
        sets=['solver.end_time="0.5 ms"'],
    )
    run(continuous)
    monkeypatch.setattr(runner, "_merge_outputs", lambda sim: None)
    error = None
    if MPI.COMM_WORLD.rank == 0:  # rank 0 alone numbers the mesh differently
        try:
            run(restarted, restart=True, comm=MPI.COMM_SELF)
        except Exception as e:  # noqa: BLE001 - raised on every rank below
            error = repr(e)
    assert MPI.COMM_WORLD.bcast(error, root=0) is None
    monkeypatch.undo()
    header, rows = _post_ecg(restarted, electrodes=_ELECTRODES)
    expected_header, expected = _post_ecg(continuous, electrodes=_ELECTRODES)
    assert header == expected_header
    assert [r[0] for r in rows] == pytest.approx([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    # Not bit for bit: the restart solved on another partition (ksp_rtol 1e-8); scrambled values
    # would change the potentials completely.
    np.testing.assert_allclose(rows, expected, rtol=1e-6, atol=1e-9)


# --- the ECG's conductivity and electrodes from a file or the geometry file -----------------
def _three(electrodes, scale=1.0):
    return {name: [*(x * scale for x in pos), 0.0] for name, pos in electrodes.items()}


def _write_csv_file(path, rows, header=True):
    if MPI.COMM_WORLD.rank == 0:
        lines = ["name,x,y,z"] if header else []
        prefix = "{name}," if header else ""
        lines += [
            (prefix.format(name=name) + f"{x!r},{y!r},{z!r}") for name, (x, y, z) in rows.items()
        ]
        path.write_text("\n".join(lines) + "\n")
    MPI.COMM_WORLD.barrier()
    return path


@pytest.mark.postprocess
def test_ecg_identity_equals_a_unit_recovery(finished):
    import dolfinx
    import io4dolfinx

    from beat.cli.geometry import build_geometry
    from beat.cli.runner import RESULTS, result_steps
    from beat.ecg import ECGRecovery, ElectrodePotentials

    _, run_rows = _post_ecg(finished, electrodes=_ELECTRODES)
    assert run_rows == _expected_potentials(finished, _ELECTRODES)

    _, rows = _post_ecg(finished, electrodes=_ELECTRODES, conductivity="identity")
    geo = build_geometry(finished.geometry, MPI.COMM_WORLD)
    v = dolfinx.fem.Function(dolfinx.fem.functionspace(geo.mesh, ("Lagrange", 1)), name="v")
    probe = ElectrodePotentials(
        ECGRecovery(v=v, sigma_b=1.0, C_m=1, M=1),
        {n: np.asarray(p) for n, p in _ELECTRODES.items()},
    )
    path = finished.output.folder / RESULTS
    expected = []
    for t, mesh in result_steps(finished.output.folder, MPI.COMM_WORLD):
        io4dolfinx.read_function(path, v, time=t, name="v", backend=IO_BACKEND, mesh_name=mesh)
        expected.append([float(t), *probe().values()])
    np.testing.assert_allclose(rows, expected, rtol=1e-12)
    assert not np.allclose(rows, run_rows, rtol=1e-6)  # the run's conductivity is another one


@pytest.mark.postprocess
def test_electrodes_from_a_csv_with_header(finished, tmp_path):
    tmp_path = MPI.COMM_WORLD.bcast(tmp_path, root=0)
    _, inline = _post_ecg(finished, electrodes=_ELECTRODES)
    file = _write_csv_file(tmp_path / "el.csv", _three(_ELECTRODES))
    header, rows = _post_ecg(finished, file=file)
    assert header == ["time", "E1", "E2", "RL"]
    np.testing.assert_allclose(rows, inline, rtol=1e-12)


@pytest.mark.postprocess
def test_electrodes_from_a_csv_without_header_with_names(finished, tmp_path):
    tmp_path = MPI.COMM_WORLD.bcast(tmp_path, root=0)
    _, inline = _post_ecg(finished, electrodes=_ELECTRODES)
    in_cm = _three(_ELECTRODES, 0.1)
    file = _write_csv_file(tmp_path / "el.csv", in_cm, header=False)
    header, rows = _post_ecg(finished, file=file, names=list(_ELECTRODES), unit="cm")
    assert header == ["time", "E1", "E2", "RL"]
    np.testing.assert_allclose(rows, inline, rtol=1e-12)


@pytest.mark.postprocess
def test_electrodes_from_the_geometry_file(tmp_path):
    import cardiac_geometries as cg
    from test_cli_geometry import file_cfg, write_recipe

    comm = MPI.COMM_WORLD
    tmp_path = comm.bcast(tmp_path, root=0)
    if comm.rank == 0:
        write_recipe(tmp_path)
    comm.barrier()
    built = tmp_path / "built.h5"
    cg.build(tmp_path / "slab.toml", built, comm)
    g = cg.geometry.Geometry.from_file(comm=comm, path=built)
    in_m = {
        "E1": [0.004, 0.0005, 0.00025],
        "E2": [-0.002, 0.0005, 0.00025],
        "RL": [0.001, 0.003, 0.00025],
    }
    g.electrodes = in_m
    g.unit = "m"
    g.save(tmp_path / "slab.h5")
    comm.barrier()
    cfg = file_cfg(tmp_path, recipe=False, postprocess={"points": {}})
    conf = load_config(cfg, environ={})
    run(conf)
    _, inline = _post_ecg(conf, electrodes=in_m, unit="m")
    header, rows = _post_ecg(conf)  # no electrodes in the config: the geometry file's
    assert header == ["time", "E1", "E2", "RL"]
    np.testing.assert_allclose(rows, inline, rtol=1e-12)
    with pytest.warns(UserWarning, match="ignored"):
        _post_ecg(conf, unit="mm")


@pytest.mark.postprocess
def test_ecg_without_electrodes_anywhere_is_refused(finished):
    finished.postprocess.ecg = ECGConfig()
    with pytest.raises(ConfigError) as e:
        run_post(finished, MPI.COMM_WORLD)
    for word in ("electrodes", "file", "geometry file"):
        assert word in str(e.value)
    assert not (finished.output.folder / "post" / "ecg.csv").exists()


def test_electrodes_and_file_together_are_refused(tmp_path):
    with pytest.raises(ValueError, match="electrodes or file"):
        ECGConfig(electrodes=_ELECTRODES, file=tmp_path / "el.csv")
    with pytest.raises(ValueError, match="names"):
        ECGConfig(electrodes=_ELECTRODES, names=["a"])


def test_the_electrodes_file_is_resolved_against_the_config(tmp_path):
    tmp_path = MPI.COMM_WORLD.bcast(tmp_path, root=0)
    data = minimal_config_dict(tmp_path, postprocess={"ecg": {"file": "el.csv"}})
    path = tmp_path / "config.toml"
    if MPI.COMM_WORLD.rank == 0:
        path.write_text(toml.dumps(data))
    MPI.COMM_WORLD.barrier()
    conf = load_config(path, environ={})
    assert conf.postprocess.ecg.file == (tmp_path / "el.csv").resolve()


@pytest.mark.postprocess
def test_a_nonzero_z_on_a_2d_mesh_is_refused(finished, tmp_path):
    tmp_path = MPI.COMM_WORLD.bcast(tmp_path, root=0)
    file = _write_csv_file(tmp_path / "el.csv", {"E1": [2.0, 0.5, 1.0]})
    finished.postprocess.ecg = ECGConfig(file=file)
    with pytest.raises(ConfigError, match="2-D mesh takes z = 0"):
        run_post(finished, MPI.COMM_WORLD)


@pytest.mark.postprocess
def test_electrodes_file_errors_are_config_errors(finished, tmp_path):
    tmp_path = MPI.COMM_WORLD.bcast(tmp_path, root=0)
    bad = tmp_path / "bad.csv"
    if MPI.COMM_WORLD.rank == 0:
        bad.write_text("a,b,c\nE1,1,2\n")
    MPI.COMM_WORLD.barrier()
    finished.postprocess.ecg = ECGConfig(file=bad)
    with pytest.raises(ConfigError, match="postprocess.ecg.file"):
        run_post(finished, MPI.COMM_WORLD)
    finished.postprocess.ecg = ECGConfig(file=tmp_path / "missing.csv")
    with pytest.raises(ConfigError, match="postprocess.ecg.file"):
        run_post(finished, MPI.COMM_WORLD)
