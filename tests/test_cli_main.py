import logging
import re
import signal
from contextlib import contextmanager

from mpi4py import MPI

import pytest
import toml
from cli_helpers import minimal_config_dict, put_sources_in_config

import beat
from beat.cli import main


@contextmanager
def _timeout(seconds: int):
    """Fail (instead of hanging forever) if the body doesn't return within ``seconds``.

    Guards MPI-deadlock regressions: if a rank-0-only failure ever again skipped the
    broadcast in ``beat.cli``'s ``init`` dispatch, the other ranks under ``mpirun`` would block
    on ``comm.bcast``/``comm.barrier`` forever instead of raising -- turning that hang into a
    clear ``TimeoutError`` instead of a stuck CI job.
    """

    def _handler(signum, frame):
        raise TimeoutError(f"timed out after {seconds}s (possible MPI deadlock)")

    old = signal.signal(signal.SIGALRM, _handler)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


@pytest.fixture
def tmp_path(tmp_path):
    """Share rank 0's ``tmp_path`` with every rank (see tests/test_cli_runner.py)."""
    return MPI.COMM_WORLD.bcast(tmp_path, root=0)


@pytest.fixture
def cfg(tmp_path):
    path = tmp_path / "config.toml"
    if MPI.COMM_WORLD.rank == 0:
        path.write_text(toml.dumps(minimal_config_dict(tmp_path)))
    MPI.COMM_WORLD.barrier()
    return path


def test_version(caplog):
    caplog.set_level(logging.INFO)
    assert main(["version"]) == 0
    assert f"fenicsx-beat: {beat.__version__}" in caplog.text


@pytest.mark.skip_in_parallel  # capsys is per-rank; only rank 0 prints the resolved config
def test_validate_config_ok_and_prints_resolved(cfg, caplog, capsys):
    caplog.set_level(logging.INFO)
    assert main(["validate-config", str(cfg), "--set", 'solver.dt="0.05 ms"']) == 0
    assert "0.05 millisecond" in capsys.readouterr().out


def test_validate_config_invalid_exit_1(cfg, caplog):
    assert main(["validate-config", str(cfg), "--set", "solver.dt=1"]) == 1
    assert "solver.dt" in caplog.text


def test_missing_config_exit_1(tmp_path, caplog):
    assert main(["run", str(tmp_path / "nope.toml")]) == 1
    assert "does not exist" in caplog.text


def test_run_and_restart(cfg, tmp_path):
    assert main(["run", str(cfg)]) == 0
    assert (tmp_path / "output" / "results.h5").exists()
    assert main(["run", str(cfg)]) == 1  # refuses without --overwrite
    assert main(["run", str(cfg), "--overwrite"]) == 0
    assert main(["run", str(cfg), "--restart", "--set", 'solver.end_time="0.5 ms"']) == 0


def test_output_folder_flag(cfg, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(["run", str(cfg), "--output-folder", "run_07"]) == 0
    assert (tmp_path / "run_07" / "results.h5").exists()


def test_env_override(cfg, tmp_path, monkeypatch):
    monkeypatch.setenv("BEAT_OUTPUT__FOLDER", str(tmp_path / "from_env"))
    assert main(["run", str(cfg)]) == 0
    assert (tmp_path / "from_env" / "results.h5").exists()


def test_solver_failure_exit_2(cfg, monkeypatch):
    import beat.cli.runner as runner

    def boom(*a, **k):
        raise runner.SolverFailure("diverged")

    monkeypatch.setattr(runner, "_time_loop", boom)
    assert main(["run", str(cfg)]) == 2


def test_init_template(tmp_path):
    target = tmp_path / "case" / "config.toml"
    assert main(["init", str(target), "--template", "niederer_benchmark"]) == 0
    assert target.is_file()
    assert main(["validate-config", str(target)]) == 0
    assert main(["init", str(target)]) == 1  # exists
    assert main(["init", str(target), "--force"]) == 0


def test_init_filesystem_error_becomes_config_error(tmp_path, monkeypatch, caplog):
    """A rank-0-only OSError (e.g. from mkdir/copyfile) during ``init`` must become a
    ConfigError raised on every rank (exit 1), never skip the broadcast and hang the others.
    """
    import beat.cli as cli

    if MPI.COMM_WORLD.rank == 0:

        def boom(target, template, force):
            raise OSError("disk full")

        monkeypatch.setattr(cli, "_init", boom)

    with _timeout(30):
        code = main(["init", str(tmp_path / "config.toml")])
    assert code == 1
    assert "disk full" in caplog.text


def test_init_unknown_template(tmp_path, caplog):
    assert main(["init", str(tmp_path / "c.toml"), "--template", "nope"]) == 1
    assert "slab" in caplog.text  # lists available templates


def test_geometry_command(cfg, tmp_path):
    assert main(["geometry", str(cfg)]) == 0


def test_dry_run(cfg, tmp_path):
    assert main(["--dry-run", "run", str(cfg)]) == 0
    assert not (tmp_path / "output").exists()


def test_unexpected_exception_exit_2(cfg, monkeypatch, caplog):
    """Anything that isn't a ConfigError/SolverFailure (gmsh, io4dolfinx, OSError, ...) is a
    runtime failure: exit 2 with a one-line error, never a traceback exiting 1."""
    import beat.cli.runner as runner

    def boom(*a, **k):
        raise AssertionError("io4dolfinx says no")

    monkeypatch.setattr(runner, "run", boom)
    assert main(["run", str(cfg)]) == 2
    assert "AssertionError: io4dolfinx says no" in caplog.text


@pytest.mark.parametrize(
    "argv",
    [["run"], ["run", "c.toml", "--no-such-flag"], ["nope"], [], ["ecg", "c.toml"]],
)
def test_usage_errors_exit_1(argv):
    assert main(argv) == 1


def test_removed_ecg_command_is_a_usage_error(capsys):
    """`beat ecg` is gone (the ECG is part of `beat post`): argparse's usage error, listing
    `post`, not a config error or a crash (Review Focus 5)."""
    assert main(["ecg", "c.toml"]) == 1
    err = capsys.readouterr().err
    assert "invalid choice: 'ecg'" in err
    assert "post" in err


def test_help_exits_0():
    assert main(["run", "--help"]) == 0


@pytest.mark.parametrize(
    "argv",
    [
        ["-v", "--log-all-cpus", "validate-config", "CFG"],
        ["validate-config", "CFG", "-v", "--log-all-cpus"],
        ["-v", "validate-config", "CFG", "--log-all-cpus"],
    ],
)
def test_global_flags_before_or_after_subcommand(cfg, monkeypatch, argv):
    import beat.cli as cli

    seen = {}

    def fake_setup_logging(level, log_all_cpus, comm):
        seen.update(level=level, log_all_cpus=log_all_cpus)

    monkeypatch.setattr(cli, "setup_logging", fake_setup_logging)
    assert main([str(cfg) if a == "CFG" else a for a in argv]) == 0
    assert seen == {"level": logging.DEBUG, "log_all_cpus": True}


def test_global_flags_default_off(cfg, monkeypatch):
    import beat.cli as cli

    seen = {}
    monkeypatch.setattr(cli, "setup_logging", lambda **kw: seen.update(kw))
    assert main(["validate-config", str(cfg)]) == 0
    assert seen["level"] == logging.INFO and seen["log_all_cpus"] is False


def test_missing_cli_extra_prints_install_hint(cfg, monkeypatch, caplog):
    import beat.cli as cli

    monkeypatch.setattr(cli, "_CLI_EXTRA_MODULES", ("no_such_module_xyz",))
    assert main(["validate-config", str(cfg)]) == 1
    assert 'pip install "fenicsx-beat[cli]"' in caplog.text


def test_missing_cli_extra_module_at_runtime_prints_install_hint(cfg, monkeypatch, caplog):
    import beat.cli.runner as runner

    def boom(*a, **k):
        raise ModuleNotFoundError("No module named 'gotranx'", name="gotranx")

    monkeypatch.setattr(runner, "run", boom)
    assert main(["run", str(cfg)]) == 1
    assert 'pip install "fenicsx-beat[cli]"' in caplog.text


def test_validate_config_missing_ode_file_exit_1(cfg, tmp_path, caplog):
    assert main(["validate-config", str(cfg), "--set", 'cell.ode_file="missing.ode"']) == 1
    assert "missing.ode" in caplog.text


def test_validate_config_warns_on_strang_with_first_order_scheme(cfg, caplog):
    caplog.set_level(logging.WARNING)
    assert main(["validate-config", str(cfg), "--set", 'solver.splitting="strang"']) == 0
    assert "'rush_larsen_2'" in caplog.text


# --- [geometry] type = "file" and run --no-prepare ---------------------------------------------


def _file_config(tmp_path):
    from test_cli_geometry import file_cfg

    return file_cfg(tmp_path)


def test_cli_run_no_prepare(tmp_path):
    from beat.cli import EXIT_CONFIG

    tmp_path = MPI.COMM_WORLD.bcast(tmp_path, root=0)
    cfg = _file_config(tmp_path)
    assert main(["run", str(cfg), "--no-prepare"]) == EXIT_CONFIG
    assert not (tmp_path / "out").exists()
    assert not (tmp_path / "slab.h5").exists()


def test_run_prepares_by_default(tmp_path):
    from beat.cli import EXIT_OK

    tmp_path = MPI.COMM_WORLD.bcast(tmp_path, root=0)
    cfg = _file_config(tmp_path)
    assert main(["run", str(cfg)]) == EXIT_OK
    assert (tmp_path / "slab.h5").exists()
    assert main(["run", str(cfg), "--no-prepare", "--overwrite"]) == EXIT_OK


def test_geometry_command_prepares_and_post_does_not_build(tmp_path):
    from beat.cli import EXIT_OK
    from beat.cli.config import ConfigError
    from beat.cli.overrides import load_config
    from beat.cli.postprocess import run_post

    comm = MPI.COMM_WORLD
    tmp_path = comm.bcast(tmp_path, root=0)
    cfg = _file_config(tmp_path)
    conf = load_config(cfg, environ={})
    with pytest.raises(ConfigError, match="results"):  # no results: refused before any build
        run_post(conf, comm)
    assert not conf.geometry.path.exists()
    assert main(["geometry", str(cfg)]) == EXIT_OK
    assert conf.geometry.path.exists()


def test_post_does_not_build(tmp_path):
    import json

    from beat.cli.config import ConfigError
    from beat.cli.overrides import load_config, physics_hash
    from beat.cli.postprocess import run_post

    comm = MPI.COMM_WORLD
    tmp_path = comm.bcast(tmp_path, root=0)
    conf = load_config(_file_config(tmp_path), environ={})
    if comm.rank == 0:
        conf.output.folder.mkdir(parents=True, exist_ok=True)
        (conf.output.folder / "results.h5").touch()
        meta = {"physics_hash": physics_hash(conf), "t": 0.0}
        (conf.output.folder / "restart.json").write_text(json.dumps(meta))
    comm.barrier()
    with pytest.raises(ConfigError, match=r"slab\.h5.*slab\.toml.*beat geometry"):
        run_post(conf, comm)
    assert not conf.geometry.path.exists()


# --- validate-config refuses missing input files ----------------------------------------------


@pytest.mark.parametrize(
    "sets, match",
    [
        (['geometry={type="file", path="none.h5"}'], r"none\.h5.*sets no recipe"),
        (
            ['geometry={type="file", path="none.h5", recipe="none.toml"}'],
            r"none\.h5.*none\.toml",
        ),
        (
            ['fields.f={file="none.h5", name="f", element="P_1", unit=""}'],
            r"fields\.f\.file.*none\.h5",
        ),
        (['activation.file="none.toml"'], r"activation\.file.*none\.toml"),
        (['postprocess.ecg={file="none.csv"}'], r"postprocess\.ecg\.file.*none\.csv"),
    ],
)
def test_validate_config_refuses_missing_input_files(cfg, caplog, sets, match):
    argv = ["validate-config", str(cfg)]
    for s in sets:
        argv += ["--set", s]
    assert main(argv) == 1
    assert re.search(match, caplog.text)


def test_validate_config_accepts_a_recipe_without_its_file(cfg, tmp_path):
    """A missing geometry file is fine when its recipe exists: `beat geometry` builds it."""
    if MPI.COMM_WORLD.rank == 0:
        (tmp_path / "slab.toml").write_text("[generator]\n")
    MPI.COMM_WORLD.barrier()
    argv = ["validate-config", str(cfg), "--set"]
    assert main([*argv, 'geometry={type="file", path="slab.h5", recipe="slab.toml"}']) == 0


def test_validate_config_does_not_ask_for_a_recipe_prescribed_ignores(cfg):
    argv = ["validate-config", str(cfg), "--set", 'activation.file="none.toml"']
    prescribed = ['activation.method="prescribed"', 'activation.times="lat"']
    assert main([*argv, *(a for s in prescribed for a in ("--set", s))]) == 0


def test_validate_config_checks_the_activation_recipe(cfg, tmp_path, caplog):
    assert main(["validate-config", str(cfg), "--set", 'activation.method="eikonal"']) == 1
    assert "[eikonal]" in caplog.text  # the recipe has no velocities
    caplog.clear()
    MPI.COMM_WORLD.barrier()
    if MPI.COMM_WORLD.rank == 0:
        (tmp_path / "activation.toml").write_text('[[source]]\ntype = "blob"\n')
    MPI.COMM_WORLD.barrier()
    assert main(["validate-config", str(cfg)]) == 1
    assert "activation.toml" in caplog.text and "blob" in caplog.text


def test_validate_config_checks_the_sources_in_the_config(cfg, caplog):
    put_sources_in_config(cfg)
    assert main(["validate-config", str(cfg)]) == 0
    argv = ["validate-config", str(cfg), "--set"]
    assert main([*argv, 'activation.method="eikonal"']) == 1
    assert "[activation.eikonal]" in caplog.text
    caplog.clear()
    assert main([*argv, 'activation.source.0.type="blob"']) == 1
    assert "blob" in caplog.text


# --- beat activation --------------------------------------------------------------------------


@pytest.fixture
def eikonal_cfg(cfg, tmp_path):
    """``cfg`` with the eikonal method, and a recipe that has velocities."""
    if MPI.COMM_WORLD.rank == 0:
        data = toml.loads(cfg.read_text())
        data["activation"]["method"] = "eikonal"
        cfg.write_text(toml.dumps(data))
        recipe = toml.loads((tmp_path / "activation.toml").read_text())
        recipe["eikonal"] = {"velocity": {"fibre": "0.5 mm/ms"}, "latency": "1 ms"}
        (tmp_path / "activation.toml").write_text(toml.dumps(recipe))
    MPI.COMM_WORLD.barrier()
    return cfg


def test_activation_command_writes_the_file(eikonal_cfg, tmp_path, caplog):
    caplog.set_level(logging.INFO)
    assert main(["activation", str(eikonal_cfg)]) == 0
    (path,) = tmp_path.glob("activation-*.h5")
    # from 1 ms, the latency, to the corner 1.06 mm from the box [0, 0.25]^2: about 2.1 ms later
    times = re.search(r"activation-\w+\.h5.*from 1 ms to (\S+) ms", caplog.text)
    assert times is not None and 3.0 < float(times[1]) < 3.5
    stamp = path.stat().st_mtime_ns
    caplog.clear()
    MPI.COMM_WORLD.barrier()
    assert main(["activation", str(eikonal_cfg)]) == 0
    assert "up to date" in caplog.text
    assert path.stat().st_mtime_ns == stamp
    MPI.COMM_WORLD.barrier()
    assert main(["activation", str(eikonal_cfg), "--set", "geometry.dx=0.2"]) == 0
    # another mesh: a file of its own, beside the first, which stays as it was
    assert path.stat().st_mtime_ns == stamp
    assert len(list(tmp_path.glob("activation-*.h5"))) == 2


def test_activation_command_builds_a_stale_geometry(tmp_path):
    cfg = _file_config(tmp_path)
    if MPI.COMM_WORLD.rank == 0:
        data = toml.loads(cfg.read_text())
        data["activation"]["method"] = "eikonal"
        data["geometry"]["fibers"] = {"type": "isotropic"}
        cfg.write_text(toml.dumps(data))
        recipe = toml.loads((tmp_path / "activation.toml").read_text())
        recipe["eikonal"] = {"velocity": {"fibre": "0.5 mm/ms"}}
        (tmp_path / "activation.toml").write_text(toml.dumps(recipe))
    MPI.COMM_WORLD.barrier()
    assert main(["activation", str(cfg)]) == 0
    assert (tmp_path / "slab.h5").exists() and len(list(tmp_path.glob("activation-*.h5"))) == 1


def test_stimulus_from_a_box_needs_no_file(cfg, tmp_path, caplog):
    caplog.set_level(logging.INFO)
    assert main(["activation", str(cfg)]) == 0
    assert "Nothing to prepare" in caplog.text
    assert list(tmp_path.glob("*.h5")) == []


def test_run_no_prepare_refuses_missing_activation_times(eikonal_cfg, tmp_path, caplog):
    assert main(["run", str(eikonal_cfg), "--no-prepare"]) == 1
    assert "activation-" in caplog.text and "beat activation" in caplog.text
    assert not list(tmp_path.glob("activation-*.h5"))
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("change", ["velocity", "geometry", "method"])
def test_run_no_prepare_refuses_a_stale_file(eikonal_cfg, tmp_path, caplog, change):
    from test_cli_stimulus import DURRER

    assert main(["activation", str(eikonal_cfg)]) == 0
    (prepared,) = tmp_path.glob("activation-*.h5")
    stamp = prepared.stat().st_mtime_ns
    argv = ["run", str(eikonal_cfg), "--no-prepare"]
    MPI.COMM_WORLD.barrier()
    if change == "geometry":
        argv += ["--set", "geometry.dx=0.2"]
    elif MPI.COMM_WORLD.rank == 0:
        path = tmp_path / "activation.toml"
        recipe = toml.loads(path.read_text())
        if change == "velocity":
            recipe["eikonal"]["velocity"]["fibre"] = "0.4 mm/ms"
        else:
            recipe["source"] = [DURRER]
        path.write_text(toml.dumps(recipe))
    if change == "method":
        argv += [
            "--set",
            'activation.method="stimulus"',
            "--set",
            'activation.amplitude="40 uA/cm**2"',
        ]
    MPI.COMM_WORLD.barrier()
    assert main(argv) == 1
    assert "activation-" in caplog.text and "beat activation" in caplog.text
    assert prepared.stat().st_mtime_ns == stamp
    assert list(tmp_path.glob("activation-*.h5")) == [prepared]  # nor computed into a new one


# --- a restart with the file geometry, regions from a field and calibrated conductivities ------


def test_restart_with_a_file_geometry_field_regions_and_calibration(tmp_path, monkeypatch):
    """The new features restart: the calibration is read back from its cache, not redone, and
    results.h5 still records the conductivities."""
    import json

    from test_cli_calibration import Recorder, num_calls
    from test_cli_fields import _build

    import beat.conduction_velocity as cv

    comm = MPI.COMM_WORLD
    stub = Recorder()
    monkeypatch.setattr(cv, "calibrate_conductivities", stub)
    _build(tmp_path, "g", value=120.0, info={"unit": "ms"})  # a P1 field `celltype`, no recipe
    data = minimal_config_dict(tmp_path, box=[0.0005] * 3) if comm.rank == 0 else None
    data = comm.bcast(data, root=0)
    data["geometry"] = {"type": "file", "path": "g.h5"}
    data["fields"] = {
        "f": {"file": "g.h5", "name": "celltype", "element": "P_1", "values": {"slow": 120}},
    }
    data["cell"]["layers"] = {"source": "field", "field": "f"}
    data["cell"]["regions"] = {"slow": {"parameters": {"tau_close": 120.0}}}
    data["ep"] = {"conductivity": {"calibrate": {"longitudinal": 0.6, "transverse": 0.3}}}
    data["solver"]["end_time"] = "0.5 ms"
    data["output"] = {"folder": "out", "save_every": "0.1 ms", "checkpoint_every": "0.1 ms"}
    cfg = tmp_path / "config.toml"
    if comm.rank == 0:
        cfg.write_text(toml.dumps(data))
    comm.barrier()

    assert main(["run", str(cfg)]) == 0
    assert main(["run", str(cfg), "--restart", "--set", 'solver.end_time="1 ms"']) == 0
    assert num_calls(stub) == 1  # the restart read the calibration from its cache
    record = json.loads((tmp_path / "out" / "run.json").read_text())
    assert record["restart"] is True and record["status"] == "finished"
    from test_cli_calibration import recorded_conductivities

    assert recorded_conductivities(tmp_path / "out") == pytest.approx(
        {"g_il": 0.31, "g_it": 0.051, "g_el": 0.71, "g_et": 0.29},
    )
