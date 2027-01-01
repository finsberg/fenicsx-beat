import json
import logging
from pathlib import Path

from mpi4py import MPI

import dolfinx
import h5py
import io4dolfinx
import numpy as np
import pytest
import toml
from cli_helpers import (
    MITCHELL_SCHAEFFER_ODE,
    in_input_order,
    minimal_config_dict,
    put_sources_in_config,
)

from beat.cli.cellmodel import build_cell_model
from beat.cli.config import ConfigError
from beat.cli.geometry import build_geometry
from beat.cli.log import MPIFileHandler
from beat.cli.overrides import load_config, physics_hash
from beat.cli.runner import (
    IO_BACKEND,
    MESH,
    RESTART,
    RESTART_META,
    RESULTS,
    SolverFailure,
    mesh_names,
    read_result_times,
    result_steps,
    run,
    stored_times,
)
from beat.odesolver import DolfinODESolver


@pytest.fixture
def tmp_path(tmp_path):
    """Share rank 0's ``tmp_path`` with every rank (see tests/test_cli_cellmodel.py).

    Under ``mpirun -n 2 pytest`` each rank is an independent pytest process with its own
    ``tmp_path``; the runner assumes one shared output folder, so every rank must use rank 0's.
    """
    return MPI.COMM_WORLD.bcast(tmp_path, root=0)


def write_cfg(tmp_path, **over):
    path = tmp_path / "config.toml"
    if MPI.COMM_WORLD.rank == 0:
        path.write_text(toml.dumps(minimal_config_dict(tmp_path, **over)))
    MPI.COMM_WORLD.barrier()
    return path


def write_recipe(path, *sources, **tables):
    """An activation recipe at ``path``, written on rank 0."""
    if MPI.COMM_WORLD.rank == 0:
        path.write_text(toml.dumps({"source": list(sources), **tables}))
    MPI.COMM_WORLD.barrier()


def test_run_writes_results_and_metadata(tmp_path):
    cfg = write_cfg(tmp_path, output={"fields": ["h"]})
    conf = load_config(cfg, environ={})
    out = run(conf)
    assert (out / "config.resolved.toml").is_file()
    meta = json.loads((out / "run.json").read_text())
    assert meta["status"] == "finished"
    assert meta["n_ranks"] == MPI.COMM_WORLD.size
    times = read_result_times(out, MPI.COMM_WORLD)
    assert np.allclose(times, [0.0, 0.1, 0.2, 0.3])
    assert len(read_result_times(out, MPI.COMM_WORLD, name="h")) == 4
    assert json.loads((out / "restart.json").read_text())["ep"]["step"] == 3


def test_existing_output_requires_overwrite(tmp_path):
    conf = load_config(write_cfg(tmp_path), environ={})
    run(conf)
    with pytest.raises(ConfigError, match="--overwrite"):
        run(conf)
    run(conf, overwrite=True)


def test_restart_without_checkpoint_errors(tmp_path):
    conf = load_config(write_cfg(tmp_path), environ={})
    with pytest.raises(ConfigError, match="restart"):
        run(conf, restart=True)


def _final_v(conf):
    """``v`` at the last saved time, in input order (see ``in_input_order``): comparable
    between runs whose meshes were built, and so possibly partitioned, separately."""
    geo = build_geometry(conf.geometry, MPI.COMM_WORLD)
    V = dolfinx.fem.functionspace(geo.mesh, ("P", 1))
    v = dolfinx.fem.Function(V)
    t, mesh = result_steps(conf.output.folder, MPI.COMM_WORLD)[-1]
    io4dolfinx.read_function(
        conf.output.folder / RESULTS,
        v,
        time=t,
        name="v",
        backend=IO_BACKEND,
        mesh_name=mesh,
    )
    return in_input_order(v)


PLAIN = {
    "godunov": {"splitting": "godunov"},
    "strang": {"splitting": "strang", "merge_half_steps": False},
}


@pytest.mark.parametrize("splitting", ["godunov", "strang"])
def test_restart_matches_continuous_run(tmp_path, splitting):
    full = load_config(
        write_cfg(
            tmp_path / "a",
            solver={"dt": "0.1 ms", "end_time": "0.6 ms", **PLAIN[splitting]},
        ),
        environ={},
    )
    run(full)
    part = load_config(
        write_cfg(
            tmp_path / "b",
            solver={"dt": "0.1 ms", "end_time": "0.3 ms", **PLAIN[splitting]},
        ),
        environ={},
    )
    run(part)
    ext = load_config(
        part_path := (tmp_path / "b" / "config.toml"),
        environ={},
        sets=['solver.end_time="0.6 ms"'],
    )
    run(ext, restart=True)
    times = read_result_times(ext.output.folder, MPI.COMM_WORLD)
    assert np.allclose(times, np.arange(7) * 0.1)
    # No duplicate timestamps were appended (io4dolfinx would return the first, stale one).
    raw = io4dolfinx.read_timestamps(
        filename=ext.output.folder / RESULTS,
        comm=MPI.COMM_WORLD,
        function_name="v",
        backend=IO_BACKEND,
    )
    assert len(raw) == 7
    assert np.array_equal(_final_v(full), _final_v(ext))
    assert part_path.is_file()
    meta = json.loads((ext.output.folder / "run.json").read_text())
    assert meta["restart"] is True
    assert meta["status"] == "finished"


def test_restart_rejects_changed_physics(tmp_path):
    cfg = write_cfg(tmp_path)
    run(load_config(cfg, environ={}))
    changed = load_config(cfg, environ={}, sets=['solver.dt="0.05 ms"'])
    with pytest.raises(ConfigError, match="physics") as e:
        run(changed, restart=True)
    assert "config.resolved.toml" in str(e.value)
    # config.resolved.toml holds only the recipe's path, so the recipe is named too
    assert f"activation.file ({changed.activation.file})" in str(e.value)


def test_restart_rejects_a_recipe_edited_between_its_two_reads(tmp_path, monkeypatch):
    """The recipe is read to decide that the run may continue, and again to build it."""
    import beat.cli.runner as runner

    cfg = write_cfg(tmp_path)
    conf = load_config(cfg, environ={})
    folder = run(conf)
    checkpoint = (folder / RESTART_META).read_text()
    written = [(folder / name).read_bytes() for name in ("run.json", "config.resolved.toml")]
    times = read_result_times(folder, MPI.COMM_WORLD)
    decide_output = runner.decide_output

    def decide_then_edit(*args, **kwargs):
        action = decide_output(*args, **kwargs)
        write_recipe(conf.activation.file, MOVED)
        return action

    monkeypatch.setattr(runner, "decide_output", decide_then_edit)
    ext = load_config(cfg, environ={}, sets=['solver.end_time="0.6 ms"'])
    with pytest.raises(ConfigError, match="physics settings differ.*activation.file"):
        run(ext, restart=True)
    MPI.COMM_WORLD.barrier()
    assert (folder / RESTART_META).read_text() == checkpoint
    for name, contents in zip(("run.json", "config.resolved.toml"), written):
        assert (folder / name).read_bytes() == contents, name
    assert np.array_equal(read_result_times(folder, MPI.COMM_WORLD), times)


def test_checkpoint_every_writes_intermediate_restart(tmp_path):
    cfg = write_cfg(tmp_path, output={"checkpoint_every": "0.1 ms"})
    out = run(load_config(cfg, environ={}))
    times = np.unique(stored_times(out / RESTART, MPI.COMM_WORLD, "v"))
    assert np.allclose(times, [0.1, 0.2, 0.3])


def test_repeated_runs_do_not_accumulate_log_handlers(tmp_path):
    conf = load_config(write_cfg(tmp_path), environ={})
    run(conf)
    run(conf, overwrite=True)
    handlers = [h for h in logging.getLogger().handlers if isinstance(h, MPIFileHandler)]
    assert handlers == []
    assert (conf.output.folder / "output.log").is_file()


def test_performance_summary_is_saved(tmp_path):
    out = run(load_config(write_cfg(tmp_path, output={"performance": True}), environ={}))
    data = json.loads((out / "performance.json").read_text())
    assert data["total_steps"] == 3  # 0.3 ms with dt = 0.1 ms; each step counted once


def test_overwrite_only_removes_beat_artifacts(tmp_path):
    # Output folder == the config's own directory: --overwrite must not delete user files.
    cfg = write_cfg(tmp_path, output={"folder": str(tmp_path)})
    conf = load_config(cfg, environ={})
    if MPI.COMM_WORLD.rank == 0:
        (tmp_path / "notes.txt").write_text("keep me")
    MPI.COMM_WORLD.barrier()
    run(conf)
    if MPI.COMM_WORLD.rank == 0:
        (tmp_path / "post").mkdir()
        (tmp_path / "post" / "old.csv").write_text("stale")
    MPI.COMM_WORLD.barrier()
    run(conf, overwrite=True)
    run(conf, overwrite=True)
    for name in ("notes.txt", "config.toml", "ms.ode"):
        assert (tmp_path / name).is_file(), name
    assert not (tmp_path / "post").exists()
    # results.h5 was replaced, not appended to (appending would write every timestamp a second time)
    raw = io4dolfinx.read_timestamps(
        filename=tmp_path / RESULTS,
        comm=MPI.COMM_WORLD,
        function_name="v",
        backend=IO_BACKEND,
    )
    assert len(raw) == 4
    assert json.loads((tmp_path / "run.json").read_text())["status"] == "finished"


def _edit_restart_meta(folder, **changes):
    if MPI.COMM_WORLD.rank == 0:
        path = folder / "restart.json"
        meta = json.loads(path.read_text())
        meta["ep"].update(changes)
        path.write_text(json.dumps(meta))
    MPI.COMM_WORLD.barrier()


def _flatten_restart_meta(folder):
    """Rewrite restart.json as beat 0.7.1/0.7.2 wrote it: flat, and without ``functions``."""
    if MPI.COMM_WORLD.rank == 0:
        path = folder / "restart.json"
        flat = dict(json.loads(path.read_text())["ep"])
        flat.pop("functions")
        path.write_text(json.dumps(flat))
    MPI.COMM_WORLD.barrier()


def test_restart_json_is_namespaced_like_pulse(tmp_path):
    conf = load_config(write_cfg(tmp_path), environ={})
    out = run(conf)
    meta = json.loads((out / "restart.json").read_text())
    assert set(meta) == {"ep"}
    assert {"t", "step", "physics_hash", "functions", "state_names", "solver"} <= set(meta["ep"])
    assert "v" in meta["ep"]["functions"]
    for name in meta["ep"]["functions"]:
        stamps = io4dolfinx.read_timestamps(
            filename=out / "restart.h5",
            comm=MPI.COMM_WORLD,
            function_name=name,
            backend=IO_BACKEND,
        )
        assert len(stamps) >= 1, name


def test_restart_from_flat_restart_json(tmp_path):
    cfg = write_cfg(tmp_path)
    conf = load_config(cfg, environ={})
    run(conf)
    _flatten_restart_meta(conf.output.folder)
    ext = load_config(cfg, environ={}, sets=['solver.end_time="0.6 ms"'])
    out = run(ext, restart=True)
    assert json.loads((out / "run.json").read_text())["status"] == "finished"
    assert json.loads((out / "restart.json").read_text())["ep"]["step"] == 6


def test_restart_time_missing_from_checkpoint_errors(tmp_path):
    cfg = write_cfg(tmp_path)
    conf = load_config(cfg, environ={})
    run(conf)
    _edit_restart_meta(conf.output.folder, t=0.25)
    ext = load_config(cfg, environ={}, sets=['solver.end_time="0.6 ms"'])
    with pytest.raises(ConfigError, match="restart.h5"):
        run(ext, restart=True)


def test_restart_when_results_are_ahead_of_checkpoint(tmp_path):
    # Simulates a job killed after results.h5 (t=0.3, 0.4) and restart.h5 (t=0.4) were written
    # but restart.json still names the t=0.2 checkpoint: the restart must neither duplicate
    # results.h5/restart.h5 timestamps nor diverge from a continuous run.
    full = load_config(
        write_cfg(tmp_path / "a", solver={"dt": "0.1 ms", "end_time": "0.6 ms"}),
        environ={},
    )
    run(full)
    cfg = write_cfg(
        tmp_path / "b",
        solver={"dt": "0.1 ms", "end_time": "0.4 ms"},
        output={"checkpoint_every": "0.2 ms", "save_every": "0.1 ms"},
    )
    part = load_config(cfg, environ={})
    run(part)
    _edit_restart_meta(part.output.folder, t=0.2, step=2)
    ext = load_config(cfg, environ={}, sets=['solver.end_time="0.6 ms"'])
    run(ext, restart=True)
    folder = ext.output.folder
    raw = io4dolfinx.read_timestamps(
        filename=folder / RESULTS,
        comm=MPI.COMM_WORLD,
        function_name="v",
        backend=IO_BACKEND,
    )
    assert len(raw) == 7
    assert np.allclose(np.unique(raw), np.arange(7) * 0.1)
    raw_ckpt = io4dolfinx.read_timestamps(
        filename=folder / "restart.h5",
        comm=MPI.COMM_WORLD,
        function_name="v",
        backend=IO_BACKEND,
    )
    assert len(raw_ckpt) == len(np.unique(raw_ckpt))
    assert np.array_equal(_final_v(full), _final_v(ext))


class _Killed(BaseException):
    """Stands in for a job killed partway through writing a checkpoint: no handler sees it."""


def test_restart_after_a_kill_partway_through_a_checkpoint(tmp_path, monkeypatch):
    # The t=0.4 checkpoint was killed after ``v`` but before the ODE states, so restart.json
    # still names t=0.2. The restarted run reaches t=0.4 again and must complete that
    # checkpoint without writing ``v`` a second time, which io4dolfinx's h5py backend refuses.
    full = load_config(
        write_cfg(tmp_path / "a", solver={"dt": "0.1 ms", "end_time": "0.6 ms"}),
        environ={},
    )
    run(full)
    cfg = write_cfg(
        tmp_path / "b",
        solver={"dt": "0.1 ms", "end_time": "0.4 ms"},
        output={"checkpoint_every": "0.2 ms", "save_every": "0.1 ms"},
    )
    part = load_config(cfg, environ={})
    write = io4dolfinx.write_function

    def killed_after_v(filename, u, *, time, name, **kwargs):
        if Path(filename).name == RESTART and np.isclose(time, 0.4) and name != "v":
            raise _Killed
        write(filename, u, time=time, name=name, **kwargs)

    monkeypatch.setattr(io4dolfinx, "write_function", killed_after_v)
    with pytest.raises(_Killed):
        run(part)
    monkeypatch.undo()
    assert json.loads((part.output.folder / "restart.json").read_text())["ep"]["t"] == 0.2

    ext = load_config(cfg, environ={}, sets=['solver.end_time="0.6 ms"'])
    run(ext, restart=True)
    folder = ext.output.folder
    names = json.loads((folder / "restart.json").read_text())["ep"]["functions"]
    for name in names:  # the t=0.4 checkpoint is complete again
        times = np.unique(stored_times(folder / RESTART, MPI.COMM_WORLD, name))
        assert np.allclose(times, [0.2, 0.4, 0.6]), name
    assert np.array_equal(_final_v(full), _final_v(ext))


def test_rank0_write_failure_raises_on_every_rank(tmp_path, monkeypatch):
    import beat.cli.runner as runner

    def fail(*args, **kwargs):
        if MPI.COMM_WORLD.rank == 0:
            raise OSError("disk full")

    monkeypatch.setattr(runner, "dump_config", fail)
    conf = load_config(write_cfg(tmp_path), environ={})
    with pytest.raises(OSError, match="disk full"):
        run(conf)


def test_overwrite_with_invalid_config_keeps_previous_results(tmp_path):
    """--overwrite must validate the config (cell model, markers, ...) *before* deleting the
    previous run's results, so a typo can never cost the old results."""
    cfg = write_cfg(tmp_path)
    conf = load_config(cfg, environ={})
    run(conf)
    before = json.loads((conf.output.folder / "run.json").read_text())
    bad = load_config(cfg, environ={}, sets=["cell.parameters.nonexistent=1"])
    with pytest.raises(ConfigError, match="nonexistent"):
        run(bad, overwrite=True)
    write_recipe(tmp_path / "bad.toml", {"type": "marker", "marker": "NOPE"})
    bad_marker = load_config(cfg, environ={}, sets=['activation.file="bad.toml"'])
    with pytest.raises(ConfigError, match="NOPE"):
        run(bad_marker, overwrite=True)
    folder = conf.output.folder
    for name in ("results.h5", "restart.h5", "restart.json", "config.resolved.toml"):
        assert (folder / name).exists(), name
    assert json.loads((folder / "run.json").read_text()) == before
    assert np.allclose(read_result_times(folder, MPI.COMM_WORLD), [0.0, 0.1, 0.2, 0.3])
    run(conf, overwrite=True)  # a valid overwrite still works, reusing the cell-model cache


def test_config_error_after_run_json_is_recorded(tmp_path):
    cfg = write_cfg(tmp_path)
    conf = load_config(cfg, environ={})
    run(conf)
    _edit_restart_meta(conf.output.folder, t=0.25)
    ext = load_config(cfg, environ={}, sets=['solver.end_time="0.6 ms"'])
    with pytest.raises(ConfigError, match="restart.h5"):
        run(ext, restart=True)
    meta = json.loads((conf.output.folder / "run.json").read_text())
    assert meta["status"] == "failed"
    assert "restart.h5" in meta["error"]


def test_rerun_before_first_checkpoint_suggests_overwrite(tmp_path):
    """A job killed before its first checkpoint leaves results.h5 but no restart.json: a
    resubmission is refused (never silently deleted) with a message pointing at --overwrite."""
    conf = load_config(write_cfg(tmp_path), environ={})
    run(conf)
    if MPI.COMM_WORLD.rank == 0:
        (conf.output.folder / "restart.json").unlink()
    MPI.COMM_WORLD.barrier()
    with pytest.raises(ConfigError, match="no restart checkpoint exists yet.*--overwrite"):
        run(conf)
    with pytest.raises(ConfigError, match="no restart checkpoint exists yet.*--overwrite"):
        run(conf, restart=True)


def test_restart_may_switch_end_time_to_num_beats_and_bcl(tmp_path, caplog):
    cfg = write_cfg(tmp_path)  # end_time = 0.3 ms
    run(load_config(cfg, environ={}))
    data = minimal_config_dict(tmp_path)
    data["solver"] = {"dt": "0.1 ms", "num_beats": 1, "BCL": "0.3 ms"}  # same end
    beats = tmp_path / "beats.toml"
    if MPI.COMM_WORLD.rank == 0:
        beats.write_text(toml.dumps(data))
    MPI.COMM_WORLD.barrier()
    run(load_config(beats, environ={}), restart=True)
    ext = load_config(beats, environ={}, sets=["solver.num_beats=2"])  # 0.6 ms
    caplog.set_level(logging.WARNING)
    run(ext, restart=True)
    times = read_result_times(ext.output.folder, MPI.COMM_WORLD)
    assert np.allclose(times, np.arange(7) * 0.1)
    # BCL paces nothing: without activation.period, warn that only the run length is set.
    if MPI.COMM_WORLD.rank == 0:
        assert "does not pace" in caplog.text


def test_run_warns_on_strang_with_first_order_scheme(tmp_path, caplog):
    caplog.set_level(logging.WARNING)
    conf = load_config(
        write_cfg(tmp_path, solver={"dt": "0.1 ms", "end_time": "0.1 ms", "splitting": "strang"}),
        environ={},
    )
    run(conf)
    assert "'rush_larsen_2'" in caplog.text


MERGED = {"splitting": "strang", "merge_half_steps": True}


def test_merged_restart_matches_continuous_run(tmp_path):
    # save every 3 steps, so steps in between really are merged
    output = {"save_every": "0.3 ms"}
    full = load_config(
        write_cfg(
            tmp_path / "a",
            solver={"dt": "0.1 ms", "end_time": "0.6 ms", **MERGED},
            output=output,
        ),
        environ={},
    )
    run(full)
    part = load_config(
        write_cfg(
            tmp_path / "b",
            solver={"dt": "0.1 ms", "end_time": "0.3 ms", **MERGED},
            output=output,
        ),
        environ={},
    )
    run(part)
    ext = load_config(tmp_path / "b" / "config.toml", environ={}, sets=['solver.end_time="0.6 ms"'])
    run(ext, restart=True)
    assert np.allclose(
        read_result_times(ext.output.folder, MPI.COMM_WORLD),
        [0.0, 0.3, 0.6],
    )
    assert np.array_equal(_final_v(full), _final_v(ext))

    plain = load_config(
        write_cfg(
            tmp_path / "c",
            solver={"dt": "0.1 ms", "end_time": "0.6 ms", **PLAIN["strang"]},
            output=output,
        ),
        environ={},
    )
    run(plain)
    # merging changed the numerics (it is not silently plain Strang)
    assert not np.array_equal(_final_v(full), _final_v(plain))


def test_merged_run_saving_every_step_is_plain_strang(tmp_path):
    # synchronizing at every save makes every step a plain Strang step
    solver = {"dt": "0.1 ms", "end_time": "0.3 ms", **PLAIN["strang"]}
    merged = load_config(
        write_cfg(
            tmp_path / "m",
            solver={**solver, "merge_half_steps": True},
            output={"save_every": "0.1 ms"},
        ),
        environ={},
    )
    plain = load_config(
        write_cfg(tmp_path / "p", solver=solver, output={"save_every": "0.1 ms"}),
        environ={},
    )
    run(merged)
    run(plain)
    assert np.array_equal(_final_v(merged), _final_v(plain))


def test_restart_rejects_changed_merge_half_steps(tmp_path):
    cfg = write_cfg(tmp_path, solver={"dt": "0.1 ms", "end_time": "0.3 ms", **PLAIN["strang"]})
    run(load_config(cfg, environ={}))
    changed = load_config(cfg, environ={}, sets=["solver.merge_half_steps=true"])
    with pytest.raises(ConfigError, match="physics"):
        run(changed, restart=True)


def test_restart_of_a_beat_0_13_run_names_the_keys_to_add(tmp_path):
    old = {
        "cell": {"scheme": "generalized_rush_larsen"},
        "solver": {"splitting": "godunov", "pde": {"linear_solver": "direct"}},
    }
    cfg = write_cfg(tmp_path, **old)
    run(load_config(cfg, environ={}))
    data = minimal_config_dict(tmp_path, **old)
    del data["cell"]["scheme"], data["solver"]["splitting"], data["solver"]["pde"]
    if MPI.COMM_WORLD.rank == 0:
        cfg.write_text(toml.dumps(data))
    MPI.COMM_WORLD.barrier()
    with pytest.raises(ConfigError, match="physics") as e:
        run(load_config(cfg, environ={}), restart=True)
    assert 'scheme = "generalized_rush_larsen" under [cell]' in str(e.value)
    assert 'splitting = "godunov" under [solver]' in str(e.value)
    assert 'linear_solver = "direct" under [solver.pde]' in str(e.value)


def _v_at(conf, t, mesh):
    """``v`` saved at ``t`` under the mesh group ``mesh``, in input order."""
    geo = build_geometry(conf.geometry, MPI.COMM_WORLD)
    v = dolfinx.fem.Function(dolfinx.fem.functionspace(geo.mesh, ("P", 1)))
    io4dolfinx.read_function(
        conf.output.folder / RESULTS,
        v,
        time=t,
        name="v",
        backend=IO_BACKEND,
        mesh_name=mesh,
    )
    return in_input_order(v)


def _run_on_rank0(conf, restart=False):
    """Run ``conf`` on rank 0 alone: that build numbers the mesh differently from a run on
    several ranks (on one rank this is an ordinary run). Raises on every rank if it fails."""
    error = None
    if MPI.COMM_WORLD.rank == 0:
        try:
            run(conf, restart=restart, comm=MPI.COMM_SELF)
        except Exception as e:  # noqa: BLE001 - raised on every rank below
            error = repr(e)
    assert MPI.COMM_WORLD.bcast(error, root=0) is None


def test_restart_on_another_partition_matches_continuous_run(tmp_path):
    """A restart whose mesh is partitioned differently must not append to the first build's
    mesh group: io4dolfinx stores the dofmap once per group and the values of every write in
    the writer's own dof numbering, so they would be read back scrambled."""
    solver = {"dt": "0.1 ms"}
    full = load_config(
        write_cfg(tmp_path / "a", solver={**solver, "end_time": "0.6 ms"}),
        environ={},
    )
    run(full)
    cfg = write_cfg(tmp_path / "b", solver={**solver, "end_time": "0.3 ms"})
    run(load_config(cfg, environ={}))
    ext = load_config(cfg, environ={}, sets=['solver.end_time="0.6 ms"'])
    _run_on_rank0(ext, restart=True)
    steps = [result_steps(c.output.folder, MPI.COMM_WORLD) for c in (full, ext)]
    assert [t for t, _ in steps[1]] == pytest.approx(np.arange(7) * 0.1)
    assert {mesh for _, mesh in steps[1]} == {MESH}  # merged at the end of the run
    for (t, a), (_, b) in zip(*steps):
        # Not bit for bit: the restart solves on another partition, to the iterative solver's
        # tolerance (ksp_rtol 1e-8). Scrambled values would be off by the size of v (about 5).
        np.testing.assert_allclose(_v_at(ext, t, b), _v_at(full, t, a), rtol=0, atol=1e-6)


def test_each_restart_writes_its_own_mesh_group_until_merged(tmp_path, monkeypatch):
    import beat.cli.runner as runner

    full = load_config(
        write_cfg(tmp_path / "a", solver={"dt": "0.1 ms", "end_time": "0.5 ms"}),
        environ={},
    )
    run(full)
    cfg = write_cfg(tmp_path / "b", solver={"dt": "0.1 ms", "end_time": "0.3 ms"})
    conf = load_config(cfg, environ={})
    run(conf)
    folder = conf.output.folder
    comm = MPI.COMM_WORLD
    # A restart that does not finish (e.g. killed by the wall time) is never merged.
    monkeypatch.setattr(runner, "_merge_outputs", lambda sim: None)
    run(load_config(cfg, environ={}, sets=['solver.end_time="0.4 ms"']), restart=True)
    monkeypatch.undo()
    assert mesh_names(folder / RESULTS, comm) == [MESH, "mesh-1"]
    assert mesh_names(folder / RESTART, comm) == [MESH, "mesh-1"]
    assert json.loads((folder / RESTART_META).read_text())["ep"]["mesh"] == "mesh-1"
    assert [m for _, m in result_steps(folder, comm)] == [MESH] * 4 + ["mesh-1"]
    t_restart, _ = result_steps(folder, comm)[4]
    before_merge = _v_at(conf, t_restart, "mesh-1")
    for name in (RESULTS, RESTART):  # left by a merge that was killed
        if comm.rank == 0:
            (folder / name).with_name(f"{Path(name).stem}.merging.h5").write_text("partial")
    comm.barrier()

    run(load_config(cfg, environ={}, sets=['solver.end_time="0.5 ms"']), restart=True)
    assert mesh_names(folder / RESULTS, comm) == [MESH]
    assert mesh_names(folder / RESTART, comm) == [MESH]
    assert not list(folder.glob("*.merging.h5"))
    assert json.loads((folder / RESTART_META).read_text())["ep"]["mesh"] == MESH
    assert np.allclose(read_result_times(folder, comm), np.arange(6) * 0.1)
    assert np.allclose(np.unique(stored_times(folder / RESTART, comm, "v")), [0.3, 0.4, 0.5])
    assert np.array_equal(_v_at(conf, t_restart, MESH), before_merge)  # the merge renumbers
    assert np.array_equal(_final_v(full), _final_v(conf))


@pytest.mark.parametrize("mesh", [None, "mesh-1"])
def test_restart_finds_the_checkpoint_in_the_default_mesh_group(tmp_path, mesh):
    """beat <= 0.17 did not name the mesh group in restart.json (None), and a run killed between
    merging restart.h5 and rewriting restart.json names a group the merge removed."""
    full = load_config(
        write_cfg(tmp_path / "a", solver={"dt": "0.1 ms", "end_time": "0.5 ms"}),
        environ={},
    )
    run(full)
    cfg = write_cfg(tmp_path / "b", solver={"dt": "0.1 ms", "end_time": "0.3 ms"})
    run(load_config(cfg, environ={}))
    folder = load_config(cfg, environ={}).output.folder
    if MPI.COMM_WORLD.rank == 0:
        meta = json.loads((folder / RESTART_META).read_text())
        assert meta["ep"].pop("mesh") == MESH
        if mesh is not None:
            meta["ep"]["mesh"] = mesh
        (folder / RESTART_META).write_text(json.dumps(meta))
    MPI.COMM_WORLD.barrier()
    ext = load_config(cfg, environ={}, sets=['solver.end_time="0.5 ms"'])
    run(ext, restart=True)
    assert np.allclose(read_result_times(folder, MPI.COMM_WORLD), np.arange(6) * 0.1)
    assert np.array_equal(_final_v(full), _final_v(ext))


def test_overwrite_after_an_unmerged_restart_starts_from_one_mesh_group(tmp_path, monkeypatch):
    import beat.cli.runner as runner

    cfg = write_cfg(tmp_path)
    conf = load_config(cfg, environ={})
    run(conf)
    monkeypatch.setattr(runner, "_merge_outputs", lambda sim: None)
    run(load_config(cfg, environ={}, sets=['solver.end_time="0.4 ms"']), restart=True)
    monkeypatch.undo()
    run(conf, overwrite=True)
    assert mesh_names(conf.output.folder / RESULTS, MPI.COMM_WORLD) == [MESH]
    assert json.loads((conf.output.folder / RESTART_META).read_text())["ep"]["mesh"] == MESH


# --- the activation recipe --------------------------------------------------------------


def _after_the_build(monkeypatch, action):
    """Run ``action`` on rank 0 once the simulation is built and before its first step."""
    import beat.cli.runner as runner

    apply_output = runner.apply_output

    def then_act(conf, decision, comm):
        apply_output(conf, decision, comm)
        if comm.rank == 0:
            action()
        comm.barrier()

    monkeypatch.setattr(runner, "apply_output", then_act)


MOVED = {"type": "box", "min": [0.0, 0.0], "max": [0.6, 0.6]}


@pytest.mark.parametrize("edit", ["rewritten", "deleted"])
def test_editing_the_recipe_during_a_run_does_not_change_its_checkpoints(
    tmp_path,
    monkeypatch,
    edit,
):
    cfg = write_cfg(tmp_path, output={"checkpoint_every": "0.1 ms"})
    conf = load_config(cfg, environ={})
    recipe = conf.activation.file
    original, at_start = recipe.read_text(), physics_hash(conf)

    def change():
        if edit == "deleted":
            recipe.unlink()
        else:
            recipe.write_text(toml.dumps({"source": [MOVED]}))

    _after_the_build(monkeypatch, change)
    out = run(conf)
    assert json.loads((out / "run.json").read_text())["status"] == "finished"
    assert json.loads((out / "run.json").read_text())["physics_hash"] == at_start
    assert json.loads((out / "restart.json").read_text())["ep"]["physics_hash"] == at_start
    monkeypatch.undo()

    ext = load_config(cfg, environ={}, sets=['solver.end_time="0.4 ms"'])
    with pytest.raises(ConfigError, match="physics|does not exist"):
        run(ext, restart=True)
    if MPI.COMM_WORLD.rank == 0:
        recipe.write_text(original)
    MPI.COMM_WORLD.barrier()
    run(ext, restart=True)


def test_the_recipe_is_checked_before_the_geometry_is_built(tmp_path, monkeypatch):
    import beat.cli.runner as runner

    def never(*args, **kwargs):
        raise AssertionError("the geometry was built")

    monkeypatch.setattr(runner, "build_geometry", never)
    conf = load_config(
        write_cfg(tmp_path, activation={"amplitude": "1 uA/cm**2"}),
        environ={},
    )
    with pytest.raises(ConfigError, match=r"source\.0 \(box\).*uA/cm\*\*3"):
        runner.build_simulation(conf)


def test_no_pacing_warning_with_an_activation_period(tmp_path, caplog):
    cfg = write_cfg(tmp_path, activation={"period": "2 ms"})
    conf = load_config(cfg, environ={})
    conf.solver.end_time, conf.solver.num_beats, conf.solver.BCL = None, 1, conf.solver.end_time
    caplog.set_level(logging.WARNING)
    run(conf)
    assert "does not pace" not in caplog.text


# --- the eikonal method -------------------------------------------------------------------

EDGE = {"type": "box", "min": [0.0, 0.0], "max": [0.25, 1.0]}
#: A foot for Mitchell-Schaeffer, whose v goes from 0 to 1: it stops at v = 0.5
FOOT = {"A": 0.01, "tau_F": "0.1 ms", "V_th": 0.5, "duration": "1 ms"}
TRANSMURAL = {
    "source": "rule",
    "rule": "transmural",
    "endo_markers": ["X0"],
    "epi_marker": "X1",
}


def write_eikonal_cfg(tmp_path, end_time="1.6 ms", pde="theta", speed=0.6, **over):
    """The minimal config activated from its left edge at ``speed`` mm/ms: 1.25 ms to cross."""
    cfg = write_cfg(
        tmp_path,
        activation={"method": "eikonal", "foot": FOOT},
        solver={"dt": "0.1 ms", "end_time": end_time, "pde": {"type": pde}},
        **over,
    )
    write_recipe(tmp_path / "activation.toml", EDGE, eikonal={"velocity": {"fibre": speed}})
    return cfg


@pytest.mark.parametrize("pde", ["theta", "none"])
def test_eikonal_restarts_bit_for_bit(tmp_path, pde):
    """The checkpoint is taken while the wave crosses the tissue."""
    full = load_config(write_eikonal_cfg(tmp_path / "a", pde=pde), environ={})
    run(full)
    cfg = write_eikonal_cfg(tmp_path / "b", end_time="0.8 ms", pde=pde)
    run(load_config(cfg, environ={}))
    ext = load_config(cfg, environ={}, sets=['solver.end_time="1.6 ms"'])
    run(ext, restart=True)
    final = _final_v(full)
    assert np.array_equal(final, _final_v(ext))
    assert final.min() > 0.5  # every node fired


def test_eikonal_restarts_bit_for_bit_in_its_second_beat(tmp_path):
    """Transmural regions, and a checkpoint while the foot of the second beat is on."""

    def config(folder, end_time):
        cfg = write_eikonal_cfg(folder, end_time=end_time, cell={"layers": TRANSMURAL})
        beats = ['activation.start="0.3 ms"', 'activation.period="2 ms"']
        return load_config(cfg, environ={}, sets=beats)

    full = config(tmp_path / "a", "4 ms")
    run(full)
    run(config(tmp_path / "b", "2.8 ms"))
    ext = config(tmp_path / "b", "4 ms")
    run(ext, restart=True)
    final = _final_v(full)
    assert np.array_equal(final, _final_v(ext))
    assert final.min() > 0.5  # every node fired


@pytest.mark.parametrize("change", ["deleted", "stale"])
def test_a_restart_never_prepares_the_activation(tmp_path, change):
    cfg = write_eikonal_cfg(tmp_path, end_time="0.2 ms")
    folder = run(load_config(cfg, environ={}))
    (prepared,) = tmp_path.glob("activation-*.h5")
    record = (folder / "run.json").read_bytes()
    if MPI.COMM_WORLD.rank == 0:
        if change == "deleted":
            prepared.unlink()
        else:
            with h5py.File(prepared, "r+") as f:
                f.attrs["beat_activation"] = json.dumps({"fingerprint": "another"})
    MPI.COMM_WORLD.barrier()
    ext = load_config(cfg, environ={}, sets=['solver.end_time="0.4 ms"'])
    with pytest.raises(ConfigError, match=r"activation-\w+\.h5.*beat activation"):
        run(ext, restart=True)
    MPI.COMM_WORLD.barrier()
    assert prepared.exists() == (change == "stale")
    assert (folder / "run.json").read_bytes() == record


@pytest.mark.parametrize("where", ["file", "config"])
def test_a_restart_with_other_activation_times_is_refused(tmp_path, where):
    """The same config can give other times, prepared again on another number of ranks or by
    another beat: the checkpoint holds the hash of its own."""
    from beat.cli import main

    cfg = write_eikonal_cfg(tmp_path, end_time="0.2 ms")
    if where == "config":
        put_sources_in_config(cfg)
    folder = run(load_config(cfg, environ={}))
    MPI.COMM_WORLD.barrier()
    (prepared,) = [
        path
        for path in (*tmp_path.glob("*.h5"), *folder.glob("activation/*.h5"))
        if "activation" in str(path.relative_to(tmp_path))
    ]
    original = prepared.read_bytes()
    comm = MPI.COMM_WORLD
    comm.barrier()

    def replace(change):
        """The same config, prepared again with other times."""
        if comm.rank == 0:
            prepared.write_bytes(original)
            with h5py.File(prepared, "r+") as f:
                record = json.loads(f.attrs["beat_activation"])
                f.attrs["beat_activation"] = json.dumps({**record, **change})
        comm.barrier()

    replace({"times": "another", "ranks": 7})
    ext = load_config(cfg, environ={}, sets=['solver.end_time="0.4 ms"'])
    with pytest.raises(ConfigError, match=rf"Cannot restart.*on 7 MPI.*on {comm.size} ranks"):
        run(ext, restart=True)
    assert json.loads((folder / "restart.json").read_text())["ep"]["step"] == 2
    comm.barrier()
    # prepared again on as many ranks as before: the same times
    if comm.rank == 0:
        prepared.unlink()
    comm.barrier()
    assert main(["activation", str(cfg)]) == 0
    run(ext, restart=True)
    comm.barrier()
    # a checkpoint from before the hash was recorded
    if comm.rank == 0:
        meta = json.loads((folder / "restart.json").read_text())
        recorded = meta["ep"].pop("activation_times")
        assert len(recorded["sha256"]) == 64 and recorded["ranks"] == comm.size
        (folder / "restart.json").write_text(json.dumps(meta))
    replace({"times": "another"})
    run(load_config(cfg, environ={}, sets=['solver.end_time="0.6 ms"']), restart=True)


def test_overwrite_keeps_the_prepared_times(tmp_path, caplog):
    """As the other caches in the output folder; and preparing first does not make it non-empty."""
    from beat.cli import main

    caplog.set_level(logging.INFO)
    cfg = write_eikonal_cfg(tmp_path, end_time="0.2 ms")
    put_sources_in_config(cfg)
    out = tmp_path / "elsewhere"
    where = ["--output-folder", str(out)]
    assert main(["activation", str(cfg), *where]) == 0
    MPI.COMM_WORLD.barrier()
    (prepared,) = (out / "activation").iterdir()
    stamp = prepared.stat().st_mtime_ns
    for argv in ([], ["--overwrite"]):
        MPI.COMM_WORLD.barrier()
        assert main(["run", str(cfg), "--no-prepare", *where, *argv]) == 0
    assert list((out / "activation").iterdir()) == [prepared]
    assert prepared.stat().st_mtime_ns == stamp
    assert list(tmp_path.glob("*.h5")) == []


def test_beat_run_rebuilds_a_stale_activation(tmp_path, caplog):
    from beat.cli import main

    caplog.set_level(logging.INFO)
    cfg = write_eikonal_cfg(tmp_path)
    conf = load_config(cfg, environ={})
    assert main(["run", str(cfg)]) == 0
    assert _final_v(conf).min() > 0.5  # the wave crossed the tissue
    caplog.clear()
    write_eikonal_cfg(tmp_path, speed=0.3, pde="none")
    assert main(["run", str(cfg), "--overwrite"]) == 0
    if MPI.COMM_WORLD.rank == 0:
        assert f"Wrote the activation times to {tmp_path / 'activation-'}" in caplog.text
    for _, f in list(_saved(conf, "v"))[-1:]:  # at 1.6 ms, half a ms after the foot starts
        x = f.function_space.tabulate_dof_coordinates()[:, 0]
        fired = np.array_equal(f.x.array > 0.1, (x - 0.25) / 0.3 < 1.2)
        assert MPI.COMM_WORLD.allreduce(fired, op=MPI.LAND)


# --- the prescribed method ----------------------------------------------------------------

#: Mitchell-Schaeffer with a stimulus of its own, by ten Tusscher's names
STIMULATED_ODE = (
    MITCHELL_SCHAEFFER_ODE.replace(
        "v_gate = 0.13",
        "v_gate = 0.13, stim_start = 0.0, stim_period = 100.0, stim_duration = 0.5, "
        "stim_amplitude = 1.0",
    ).replace(
        "- v / tau_out",
        "- v / tau_out + Conditional(And(Ge(phase, stim_start), "
        "Le(phase, stim_start + stim_duration)), stim_amplitude, 0)",
    )
    + "phase = time - floor(time / stim_period) * stim_period\n"
)


@pytest.mark.parametrize("pde", ["theta", "none"])
def test_prescribed_restarts_bit_for_bit(tmp_path, pde):
    """In the second beat, with regions, while the nodes fire one after the other."""

    def config(folder, end_time):
        folder.mkdir(exist_ok=True)
        ode, times = folder / "stimulated.ode", folder / "times.h5"
        if MPI.COMM_WORLD.rank == 0:
            ode.write_text(STIMULATED_ODE)
        table = {"file": str(times), "name": "t_a", "element": "P_1", "unit": "ms"}
        cfg = write_cfg(
            folder,
            activation={"method": "prescribed", "times": "t_a", "start": "0.1 ms"}
            | {"period": "2 ms"},
            cell={"ode_file": str(ode), "layers": TRANSMURAL},
            solver={"dt": "0.1 ms", "end_time": end_time, "pde": {"type": pde}},
            fields={"t_a": table},
        )
        conf = load_config(cfg, environ={})
        if not MPI.COMM_WORLD.bcast(times.exists(), root=0):
            geo = build_geometry(conf.geometry, MPI.COMM_WORLD)
            f = dolfinx.fem.Function(dolfinx.fem.functionspace(geo.mesh, ("P", 1)), name="t_a")
            f.interpolate(lambda x: 1.2 * x[0])
            io4dolfinx.write_function(times, f, name="t_a", backend=IO_BACKEND, on_input_mesh=True)
            MPI.COMM_WORLD.barrier()
        return conf

    full = config(tmp_path / "a", "4 ms")
    run(full)
    first = config(tmp_path / "b", "2.7 ms")
    run(first)
    halfway = _final_v(first)
    ext = config(tmp_path / "b", "4 ms")
    run(ext, restart=True)
    final = _final_v(full)
    assert np.array_equal(final, _final_v(ext))
    assert final.min() > 0.5 and not np.array_equal(halfway, final)


# --- no PDE ------------------------------------------------------------------------------


def write_no_pde_cfg(tmp_path, end_time="1 ms", **over):
    """The minimal config without a PDE or a stimulus, its cells started off rest (v = 0 is an
    equilibrium of the model), so that they fire on their own."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    ode = tmp_path / "excited.ode"
    if MPI.COMM_WORLD.rank == 0:
        ode.write_text(MITCHELL_SCHAEFFER_ODE.replace("v = 0.0,", "v = 0.5,"))
    MPI.COMM_WORLD.barrier()
    return write_cfg(
        tmp_path,
        activation=None,
        cell={"ode_file": str(ode)},
        solver={"dt": "0.1 ms", "end_time": end_time, "pde": {"type": "none"}},
        **over,
    )


def _saved(conf, name):
    """``name`` at every saved time of results.h5, as Functions on a build of the mesh."""
    geo = build_geometry(conf.geometry, MPI.COMM_WORLD)
    V = dolfinx.fem.functionspace(geo.mesh, ("P", 1))
    for t, mesh in result_steps(conf.output.folder, MPI.COMM_WORLD):
        f = dolfinx.fem.Function(V)
        io4dolfinx.read_function(
            conf.output.folder / RESULTS,
            f,
            time=t,
            name=name,
            backend=IO_BACKEND,
            mesh_name=mesh,
        )
        f.x.scatter_forward()
        yield t, f


def test_no_pde_runs_the_cells_alone(tmp_path):
    cfg = write_no_pde_cfg(tmp_path, output={"fields": ["h"], "performance": True})
    conf = load_config(cfg, environ={})
    run(conf)

    cell = build_cell_model(conf.cell, tmp_path / "reference", MPI.COMM_WORLD)
    point = dolfinx.mesh.create_unit_interval(MPI.COMM_SELF, 1)
    v = dolfinx.fem.Function(dolfinx.fem.functionspace(point, ("P", 1)))
    one_cell = DolfinODESolver(
        v_ode=v,
        v_pde=v,
        fun=cell.fun,
        init_states=cell.init_states[0],
        parameters=cell.parameters[0],
        num_states=len(cell.state_names),
        v_index=cell.v_index,
    )
    expected = [one_cell.values[:, 0].copy()]
    for step in range(10):
        one_cell.step(step * 0.1, 0.1)
        expected.append(one_cell.values[:, 0].copy())
    assert expected[-1][cell.v_index] - expected[0][cell.v_index] > 0.01  # the cell moved

    for name in ("v", "h"):
        saved = list(_saved(conf, name))
        assert [t for t, _ in saved] == pytest.approx(np.arange(11) * 0.1)
        for (_, f), states in zip(saved, expected):
            value = states[cell.state_names.index(name)]
            np.testing.assert_allclose(f.x.array, value, rtol=0, atol=1e-12)


@pytest.mark.parametrize("first_leg", ["same-ranks", "serial"])
def test_no_pde_restarts_bit_for_bit(tmp_path, first_leg):
    """``serial`` writes the checkpoint on one rank and continues it on all of them."""
    full = load_config(write_no_pde_cfg(tmp_path / "a", end_time="0.6 ms"), environ={})
    run(full)
    cfg = write_no_pde_cfg(tmp_path / "b", end_time="0.3 ms")
    part = load_config(cfg, environ={})
    if first_leg == "serial":
        _run_on_rank0(part)
    else:
        run(part)
    ext = load_config(cfg, environ={}, sets=['solver.end_time="0.6 ms"'])
    run(ext, restart=True)
    assert np.allclose(read_result_times(ext.output.folder, MPI.COMM_WORLD), np.arange(7) * 0.1)
    assert np.array_equal(_final_v(full), _final_v(ext))


def test_no_pde_detects_non_finite(tmp_path, monkeypatch):
    import beat.cli.runner as runner

    build_ode = runner.build_ode

    def with_a_nan_state(*args, **kwargs):
        ode = build_ode(*args, **kwargs)
        if MPI.COMM_WORLD.rank == 0:  # one gate at one node
            ode.values[1 - ode.v_index, 0] = np.nan
        return ode

    monkeypatch.setattr(runner, "build_ode", with_a_nan_state)
    conf = load_config(write_no_pde_cfg(tmp_path), environ={})
    with pytest.raises(SolverFailure, match="Non-finite"):
        run(conf)
    assert json.loads((conf.output.folder / "run.json").read_text())["status"] == "failed"


def test_refused_restart_without_activation_does_not_name_a_recipe(tmp_path):
    cfg = write_no_pde_cfg(tmp_path)
    run(load_config(cfg, environ={}))
    changed = load_config(cfg, environ={}, sets=['solver.dt="0.05 ms"'])
    with pytest.raises(ConfigError, match="physics") as e:
        run(changed, restart=True)
    assert "activation.file" not in str(e.value)
