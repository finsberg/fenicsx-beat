import json

from mpi4py import MPI

import numpy as np
import pytest

from beat.cli.config import Config, ConfigError
from beat.cli.geometry import (
    _install_generated,
    build_conductivity,
    build_fibers,
    build_geometry,
    cache_folder,
    default_endo_markers,
    get_marker,
)


def geom(tmp_path, **g):
    return Config.model_validate(
        {
            "geometry": g,
            "cell": {"ode_file": "m.ode"},
            "solver": {"dt": "0.1 ms", "end_time": "1 ms"},
        },
    )


def test_interval_has_end_markers(tmp_path):
    conf = geom(tmp_path, type="interval", length=1.0, dx=0.1)
    geo = build_geometry(conf.geometry, MPI.COMM_WORLD)
    assert geo.mesh.topology.dim == 1
    assert set(geo.markers) == {"X0", "X1"}
    n = geo.mesh.comm.allreduce(len(geo.ffun.find(geo.markers["X0"][0])), op=MPI.SUM)
    assert n == 1


def test_rectangle_and_box_slab_markers(tmp_path):
    rect = build_geometry(
        geom(tmp_path, type="rectangle", lx=1, ly=0.5, dx=0.25).geometry,
        MPI.COMM_WORLD,
    )
    assert set(rect.markers) == {"X0", "X1", "Y0", "Y1"}
    box = build_geometry(
        geom(tmp_path, type="box_slab", lx=1, ly=0.5, lz=0.5, dx=0.25).geometry,
        MPI.COMM_WORLD,
    )
    assert set(box.markers) == {"X0", "X1", "Y0", "Y1", "Z0", "Z1"}
    assert box.f0 is not None


def test_get_marker_unknown_lists_available(tmp_path):
    geo = build_geometry(
        geom(tmp_path, type="interval", length=1.0, dx=0.5).geometry,
        MPI.COMM_WORLD,
    )
    with pytest.raises(ConfigError, match="X0"):
        get_marker(geo, "ENDO")


@pytest.mark.parametrize(
    "names, expected",
    [
        (["ENDO", "EPI", "BASE"], ["ENDO"]),  # slab, LV ellipsoid
        (["LV", "RV", "EPI", "BASE"], ["LV", "RV"]),  # BiV ellipsoid
        (["LV_ENDO", "RV_ENDO", "EPI", "MV", "AV", "TV", "PV"], ["LV_ENDO", "RV_ENDO"]),  # UKB BiV
        (["LV_ENDO", "RV_SEPTUM", "EPI", "MV", "AV"], ["LV_ENDO"]),  # UKB LV only
    ],
)
def test_default_endo_markers(tmp_path, names, expected):
    geo = build_geometry(
        geom(tmp_path, type="interval", length=1.0, dx=0.5).geometry,
        MPI.COMM_WORLD,
    )
    geo.markers = {name: (i + 1, 2) for i, name in enumerate(names)}
    assert default_endo_markers(geo) == expected


def test_from_geometry_fibers_requires_f0(tmp_path):
    conf = geom(tmp_path, type="rectangle", dx=0.5, fibers={"type": "from_geometry"})
    geo = build_geometry(conf.geometry, MPI.COMM_WORLD)
    with pytest.raises(ConfigError, match="fiber"):
        build_fibers(geo, conf.geometry.fibers)


def test_axis_fibers_and_isotropic_conductivity(tmp_path):
    conf = geom(tmp_path, type="rectangle", dx=0.5, fibers={"type": "axis", "direction": "y"})
    geo = build_geometry(conf.geometry, MPI.COMM_WORLD)
    f0 = build_fibers(geo, conf.geometry.fibers)
    assert np.allclose(f0.value, [0.0, 1.0])
    iso = geom(tmp_path, type="rectangle", dx=0.5)
    M = build_conductivity(iso.ep, geo, iso.geometry.fibers)
    assert isinstance(M, float) and M > 0


@pytest.mark.skip_in_parallel
def test_generated_slab_is_cached(tmp_path):
    pytest.importorskip("cardiac_geometries")
    conf = geom(
        tmp_path,
        type="slab",
        lx=1.0,
        ly=0.3,
        lz=0.3,
        dx=0.15,
        folder=str(tmp_path / "geo"),
    )
    geo = build_geometry(conf.geometry, MPI.COMM_WORLD)
    assert geo.f0 is not None and "X0" in geo.markers
    sub = cache_folder(conf.geometry)
    assert sub.parent == tmp_path / "geo"
    stamp = (sub / "beat_geometry.json").stat().st_mtime_ns
    build_geometry(conf.geometry, MPI.COMM_WORLD)
    assert (sub / "beat_geometry.json").stat().st_mtime_ns == stamp


@pytest.mark.skip_in_parallel
def test_generated_slab_recovers_from_corrupt_cache_metadata(tmp_path):
    pytest.importorskip("cardiac_geometries")
    conf = geom(
        tmp_path,
        type="slab",
        lx=1.0,
        ly=0.3,
        lz=0.3,
        dx=0.15,
        folder=str(tmp_path / "geo"),
    )
    build_geometry(conf.geometry, MPI.COMM_WORLD)
    meta = cache_folder(conf.geometry) / "beat_geometry.json"
    meta.write_text("{not valid json")

    # A corrupt/truncated metadata file (e.g. left behind by a killed job) must be treated as
    # "needs regeneration", not raise (which would deadlock the other ranks under MPI).
    geo = build_geometry(conf.geometry, MPI.COMM_WORLD)
    assert geo.f0 is not None and "X0" in geo.markers
    # Regeneration must have replaced the corrupt file with a valid one.
    assert json.loads(meta.read_text())["hash"]


def _slab(tmp_path, folder, dx=0.15):
    return geom(tmp_path, type="slab", lx=1.0, ly=0.3, lz=0.3, dx=dx, folder=str(folder))


@pytest.mark.skip_in_parallel
@pytest.mark.parametrize("sub", ["geo", "."])
def test_regeneration_never_deletes_user_files(tmp_path, sub):
    """A stale/changed geometry cache must never delete geometry.folder or anything beat did
    not create there -- geometry.folder may well be the config's own directory (folder=".").
    """
    pytest.importorskip("cardiac_geometries")
    folder = (tmp_path / sub).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    (tmp_path / "config.toml").write_text("user config")
    (tmp_path / "my_model.ode").write_text("user ode")
    (folder / "notes.txt").write_text("keep me")
    a = _slab(tmp_path, folder, dx=0.15)
    build_geometry(a.geometry, MPI.COMM_WORLD)
    b = _slab(tmp_path, folder, dx=0.3)  # param change -> a new, separate cache entry
    geo = build_geometry(b.geometry, MPI.COMM_WORLD)
    assert "X0" in geo.markers
    for f in (tmp_path / "config.toml", tmp_path / "my_model.ode", folder / "notes.txt"):
        assert f.is_file(), f
    sub_a, sub_b = cache_folder(a.geometry), cache_folder(b.geometry)
    assert sub_a != sub_b and sub_a.parent == sub_b.parent == folder
    assert (sub_a / "beat_geometry.json").is_file()
    assert (sub_b / "beat_geometry.json").is_file()
    # Corrupt cache entry: only that beat-created subfolder is regenerated.
    (sub_a / "beat_geometry.json").write_text("{corrupt")
    build_geometry(a.geometry, MPI.COMM_WORLD)
    assert json.loads((sub_a / "beat_geometry.json").read_text())["hash"]
    assert (folder / "notes.txt").is_file() and (sub_b / "beat_geometry.json").is_file()


@pytest.mark.skip_in_parallel
def test_generator_missing_optional_package_is_config_error(tmp_path, monkeypatch):
    """e.g. BiV/UKB fibers need fenicsx-ldrb: a missing optional package is a config error
    (exit 1) with the package named, not a runtime failure, and leaves no temp folder behind."""
    cg = pytest.importorskip("cardiac_geometries")

    def needs_ldrb(**kwargs):
        raise ImportError("To create fibers you need to install the ldrb package")

    monkeypatch.setattr(cg.mesh, "slab", needs_ldrb)
    conf = _slab(tmp_path, tmp_path / "geo")
    with pytest.raises(ConfigError, match="ldrb"):
        build_geometry(conf.geometry, MPI.COMM_WORLD)
    assert not list((tmp_path / "geo").glob(".tmp-*"))


def test_install_generated_reuses_entry_completed_by_another_job(tmp_path):
    """Two jobs generating the same hash concurrently: the second to finish keeps the first's
    complete entry and discards its own temporary folder."""
    if MPI.COMM_WORLD.rank != 0:
        return
    target = tmp_path / "abc"
    target.mkdir()
    (target / "beat_geometry.json").write_text(json.dumps({"type": "slab", "hash": "h"}))
    (target / "mesh.txt").write_text("first job")
    tmp = tmp_path / ".tmp-abc-1"
    tmp.mkdir()
    (tmp / "mesh.txt").write_text("second job")
    _install_generated(tmp, target, "slab", "h")
    assert not tmp.exists()
    assert (target / "mesh.txt").read_text() == "first job"
    # A stale (hash-mismatch) entry is replaced.
    tmp.mkdir()
    (tmp / "mesh.txt").write_text("fresh")
    _install_generated(tmp, target, "slab", "h2")
    assert (target / "mesh.txt").read_text() == "fresh"
    assert json.loads((target / "beat_geometry.json").read_text())["hash"] == "h2"
    assert not tmp.exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["abc"]


def test_a_folder_without_a_geometry_file_is_refused(tmp_path):
    """A geometry folder is read through its geometry.h5 (or geometry.bp): one with neither,
    such as one written by cardiac-geometriesx's save_folder before io4dolfinx files, is
    refused with the reason."""
    pytest.importorskip("cardiac_geometries")
    from beat.cli.geometry import _from_folder

    (tmp_path / "mesh.xdmf").write_text("")
    with pytest.raises(ConfigError, match="holds no geometry.h5 or geometry.bp"):
        _from_folder(tmp_path, MPI.COMM_SELF)


# --- type = "file": a geometry file, built from its recipe when stale -------------------------

SLAB_RECIPE = """\
[generator]
type = "slab"
lx = 0.002
ly = 0.001
lz = 0.0005
dx = {dx}
unit = "{unit}"
"""


def write_recipe(folder, dx=0.0005, unit="m"):
    path = folder / "slab.toml"
    path.write_text(SLAB_RECIPE.format(dx=dx, unit=unit))
    return path


def file_conf(folder, **kwargs):
    from beat.cli.config import FileGeometry

    return FileGeometry(path=folder / "slab.h5", recipe=folder / "slab.toml", **kwargs)


def n_cells(geo):
    return geo.mesh.topology.index_map(geo.mesh.topology.dim).size_global


@pytest.fixture
def shared(tmp_path):
    return MPI.COMM_WORLD.bcast(tmp_path, root=0)


def file_cfg(folder, unit=None, recipe=True, **sections):
    """A config file (a 3D slab in metres, built from its recipe) for ``main``/``load_config``."""
    from cli_helpers import minimal_config_dict

    comm = MPI.COMM_WORLD
    if comm.rank == 0:
        write_recipe(folder)
    comm.barrier()
    data = minimal_config_dict(folder, **sections)
    geometry = {"type": "file", "path": "slab.h5"}
    if recipe:
        geometry["recipe"] = "slab.toml"
    if unit is not None:
        geometry["unit"] = unit
    data["geometry"] = geometry
    data["stimulus"] = [
        {
            "type": "box",
            "min": [0.0, 0.0, 0.0],
            "max": [0.0005, 0.0005, 0.0005],
            "amplitude": "50000 uA/cm**3",
            "duration": "1 ms",
        },
    ]
    data["output"] = {"folder": "out", "save_every": "0.1 ms"}
    path = folder / "config.toml"
    if comm.rank == 0:
        import toml

        path.write_text(toml.dumps(data))
    comm.barrier()
    return path


def test_file_geometry_reads_the_file(shared):
    import cardiac_geometries as cg

    if MPI.COMM_WORLD.rank == 0:
        write_recipe(shared)
    MPI.COMM_WORLD.barrier()
    cg.build(shared / "slab.toml", shared / "slab.h5", MPI.COMM_WORLD)
    conf = file_conf(shared)
    assert conf.unit is None
    assert conf.fibers.type == "from_geometry"
    geo = build_geometry(conf, MPI.COMM_WORLD)
    assert {"X0", "X1", "Y0", "Y1", "Z0", "Z1"} <= set(geo.markers)
    assert geo.f0 is not None
    assert geo.unit == "m"


def test_cli_geometry_carries_the_file_data(shared):
    import cardiac_geometries as cg
    import dolfinx

    comm = MPI.COMM_WORLD
    if comm.rank == 0:
        write_recipe(shared)
    comm.barrier()
    path = shared / "slab.h5"
    cg.build(shared / "slab.toml", path, comm)
    g = cg.geometry.Geometry.from_file(comm=comm, path=path)
    V = dolfinx.fem.functionspace(g.mesh, ("Lagrange", 1))
    field = dolfinx.fem.Function(V, name="celltype")
    field.x.array[:] = 2.0
    g.additional_data = {"celltype": field}
    g.additional_data_info = {"celltype": {"unit": "", "description": "a field"}}
    g.info = {"label": "test"}
    g.electrodes = {"V1": [0.001, 0.0005, 0.0003]}
    g.unit = "m"
    saved = shared / "saved.h5"
    g.save(saved)
    comm.barrier()
    from beat.cli.config import FileGeometry

    geo = build_geometry(FileGeometry(path=saved), comm)
    assert geo.unit == "m"
    assert set(geo.additional_data) == {"celltype"}
    assert np.allclose(geo.additional_data["celltype"].x.array, 2.0)
    assert geo.additional_data_info["celltype"]["description"] == "a field"
    assert geo.info["label"] == "test"
    assert geo.electrodes == {"V1": [0.001, 0.0005, 0.0003]}


def test_other_geometries_have_no_unit_or_file_data():
    geo = build_geometry(
        geom(None, type="interval", length=1.0, dx=0.5).geometry,
        MPI.COMM_WORLD,
    )
    assert geo.unit is None
    assert geo.info == {}
    assert geo.additional_data == {}
    assert geo.additional_data_info == {}
    assert geo.electrodes == {}


def test_recipe_is_built_once_and_rebuilt_when_stale(shared):
    comm = MPI.COMM_WORLD
    if comm.rank == 0:
        write_recipe(shared)
    comm.barrier()
    conf = file_conf(shared)
    first = build_geometry(conf, comm)
    stamp = conf.path.stat().st_mtime_ns
    cells = n_cells(first)
    comm.barrier()
    build_geometry(conf, comm)
    assert conf.path.stat().st_mtime_ns == stamp  # up to date: not rebuilt
    comm.barrier()
    if comm.rank == 0:
        write_recipe(shared, dx=0.00025)
    comm.barrier()
    again = build_geometry(conf, comm)
    assert conf.path.stat().st_mtime_ns != stamp
    assert n_cells(again) > cells


def test_recipe_is_built_on_two_ranks(shared):
    comm = MPI.COMM_WORLD
    if comm.rank == 0:
        write_recipe(shared)
    comm.barrier()
    geo = build_geometry(file_conf(shared), comm)
    counts = comm.allgather(n_cells(geo))
    assert len(set(counts)) == 1
    assert counts[0] > 0
    assert [p.name for p in shared.iterdir() if p.suffix == ".h5"] == ["slab.h5"]


def test_no_prepare_refuses_a_stale_file(shared):
    comm = MPI.COMM_WORLD
    if comm.rank == 0:
        write_recipe(shared)
    comm.barrier()
    conf = file_conf(shared)
    with pytest.raises(ConfigError, match=r"slab\.h5.*slab\.toml.*beat geometry"):
        build_geometry(conf, comm, prepare=False)
    assert not conf.path.exists()  # nothing was built
    build_geometry(conf, comm)
    comm.barrier()
    if comm.rank == 0:
        write_recipe(shared, dx=0.00025)
    comm.barrier()
    stamp = conf.path.stat().st_mtime_ns
    with pytest.raises(ConfigError, match=r"slab\.h5.*slab\.toml.*beat geometry"):
        build_geometry(conf, comm, prepare=False)
    assert conf.path.stat().st_mtime_ns == stamp


def test_the_refusal_texts_are_neutral_for_every_command(shared):
    from beat.cli.config import FileGeometry

    comm = MPI.COMM_WORLD
    if comm.rank == 0:
        write_recipe(shared)
    comm.barrier()
    with pytest.raises(ConfigError, match=r"this command builds nothing") as e:
        build_geometry(file_conf(shared), comm, prepare=False)
    assert "--no-prepare" not in str(e.value)
    assert "is missing or out of date with its recipe" in str(e.value)
    with pytest.raises(ConfigError, match=r"make the file, or set `recipe` and run") as e:
        build_geometry(FileGeometry(path=shared / "none.h5"), comm)
    assert "does not exist, and [geometry] sets no recipe to build it from" in str(e.value)
    assert "`beat geometry`" in str(e.value)


def test_file_unit_mismatch_warns(shared):
    import warnings

    comm = MPI.COMM_WORLD
    if comm.rank == 0:
        write_recipe(shared)
    comm.barrier()
    with pytest.warns(UserWarning, match=r"'cm'.*'m'"):
        geo = build_geometry(file_conf(shared, unit="cm"), comm)
    assert geo.unit == "m"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert build_geometry(file_conf(shared, unit="m"), comm).unit == "m"
        assert build_geometry(file_conf(shared), comm).unit == "m"


def test_file_unit_spelled_otherwise_does_not_warn(shared):
    """The units are compared, not their spellings: "millimeter" is the file's "mm"."""
    import warnings

    comm = MPI.COMM_WORLD
    if comm.rank == 0:
        write_recipe(shared, unit="mm")
    comm.barrier()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert build_geometry(file_conf(shared, unit="millimeter"), comm).unit == "mm"


def test_a_file_config_accepts_a_unit_that_is_not_the_files(shared):
    """The config-time validator must not refuse the config's unit: the file's wins later."""
    from beat.cli.config import FileGeometry

    assert FileGeometry(path=shared / "a.h5", unit="cm").unit == "cm"
    with pytest.raises(ValueError, match="length unit"):
        FileGeometry(path=shared / "a.h5", unit="s")


def test_mesh_unit_is_the_files_for_a_file_geometry():
    from types import SimpleNamespace

    from beat.cli.geometry import mesh_unit

    conf = SimpleNamespace(geometry=SimpleNamespace(unit="mm"))
    assert mesh_unit(conf, SimpleNamespace(unit="m")) == "m"
    assert mesh_unit(conf, SimpleNamespace(unit=None)) == "mm"


def test_an_injected_geometry_without_a_unit_is_refused():
    from types import SimpleNamespace

    from beat.cli.geometry import mesh_unit

    conf = SimpleNamespace(geometry=SimpleNamespace(unit=None))
    with pytest.raises(ConfigError, match="must carry its unit"):
        mesh_unit(conf, SimpleNamespace(unit=None))


def test_the_simulation_gets_the_files_unit(shared, monkeypatch):
    import beat.cli.runner as runner

    comm = MPI.COMM_WORLD
    from beat.cli.overrides import load_config

    conf = load_config(file_cfg(shared, unit="cm"), environ={})
    seen = {}
    original = runner.build_stimuli

    def spy(stimuli, geo, ep, time, unit, t_end):
        seen["unit"] = unit
        return original(stimuli, geo, ep, time, unit, t_end)

    monkeypatch.setattr(runner, "build_stimuli", spy)
    with pytest.warns(UserWarning, match=r"'cm'.*'m'"):
        runner.build_simulation(conf, comm)
    assert seen["unit"] == "m"


def test_the_ecg_scale_uses_the_files_unit(shared, monkeypatch):
    import beat.cli.postprocess as post
    from beat.cli.overrides import load_config
    from beat.cli.runner import build_simulation

    comm = MPI.COMM_WORLD
    path = file_cfg(
        shared,
        postprocess={"ecg": {"electrodes": {"A": [1.0, 0.0, 0.0]}, "unit": "mm"}},
    )
    conf = load_config(path, environ={})
    sim = build_simulation(conf, comm)
    seen = {}

    def spy(recovery, points):
        seen["points"] = points

    monkeypatch.setattr(post, "ElectrodePotentials", spy)
    post._ecg_setup(conf, sim.geo, sim.pde.state)
    assert np.allclose(seen["points"]["A"], [0.001, 0.0, 0.0])  # 1 mm in the file's metres


def test_a_file_that_is_not_a_geometry_is_a_config_error(shared):
    from beat.cli.config import FileGeometry

    comm = MPI.COMM_WORLD
    if comm.rank == 0:
        (shared / "bad.h5").write_text("not a geometry")
    comm.barrier()
    with pytest.raises(ConfigError, match=r"bad\.h5.*beat geometry"):
        build_geometry(FileGeometry(path=shared / "bad.h5"), comm)
