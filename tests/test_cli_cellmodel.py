import hashlib
import json

from mpi4py import MPI

import dolfinx
import numpy as np
import pytest
from cli_helpers import minimal_config_dict, without_activation

from beat.cli.cellmodel import build_cell_model, build_regions, state_index
from beat.cli.config import Config, ConfigError
from beat.cli.fields import Field
from beat.cli.geometry import build_geometry


@pytest.fixture
def tmp_path(tmp_path):
    """Override pytest's built-in ``tmp_path`` so every rank shares rank 0's directory.

    Every test in this module exercises the on-disk, rank-0-only codegen/steady-state cache
    (`load_module`/`_steady_state`), which assumes ``cache_dir`` is a *shared* path across ranks
    (true in production, where it's an absolute path resolved from the config file). But under
    `mpirun -n 2 pytest`, each rank runs a fully independent pytest process with its own
    ``tmp_path`` fixture value, and that value is NOT rank-synchronized (verified directly: two
    ranks get e.g. ``/tmp/pytest-of-root/pytest-50/test_tmp0`` and ``.../pytest-51/...``). Note
    that a plain local re-bcast *inside* a helper (e.g. `conf_with`) is not enough: reassigning a
    local variable there doesn't change the caller's own ``tmp_path`` used e.g. for
    ``tmp_path / "cache"`` — the override has to happen at the fixture itself so every use of
    ``tmp_path`` in a test body sees the same, shared value.
    """
    return MPI.COMM_WORLD.bcast(tmp_path, root=0)


def conf_with(tmp_path, **cell):
    # `tmp_path` is already shared across ranks (see the `tmp_path` fixture override above), so
    # only rank 0 needs to do the actual `.ode`-file write that `minimal_config_dict` performs;
    # every rank then gets an identical `data` dict via `bcast` (which also synchronizes: no
    # rank can proceed to read the file before rank 0's write is visible to it).
    comm = MPI.COMM_WORLD
    data = minimal_config_dict(tmp_path) if comm.rank == 0 else None
    comm.barrier()
    data = comm.bcast(data, root=0)
    data["cell"].update(cell)
    return Config.model_validate(data)


def test_codegen_is_cached_by_content(tmp_path):
    conf = conf_with(tmp_path)
    m1 = build_cell_model(conf.cell, tmp_path / "cache", MPI.COMM_WORLD)
    files = sorted((tmp_path / "cache").glob("cell_model_*.py"))
    assert len(files) == 1
    build_cell_model(conf.cell, tmp_path / "cache", MPI.COMM_WORLD)
    assert sorted((tmp_path / "cache").glob("cell_model_*.py")) == files
    assert m1.state_names == ["v", "h"]
    assert m1.v_index == 0


def test_parameter_overrides_and_unknown_parameter(tmp_path):
    conf = conf_with(tmp_path, parameters={"tau_in": 0.5})
    model = build_cell_model(conf.cell, tmp_path / "cache", MPI.COMM_WORLD)
    idx = model.module["parameter_index"]("tau_in")
    assert model.parameters[0][idx] == pytest.approx(0.5)
    bad = conf_with(tmp_path, parameters={"tau_typo": 0.5})
    with pytest.raises(ConfigError, match="tau_typo"):
        build_cell_model(bad.cell, tmp_path / "cache", MPI.COMM_WORLD)


def test_unknown_v_name(tmp_path):
    with pytest.raises(ConfigError, match="V"):
        build_cell_model(conf_with(tmp_path, v_name="V").cell, tmp_path / "c", MPI.COMM_WORLD)


def test_state_index_unknown(tmp_path):
    model = build_cell_model(conf_with(tmp_path).cell, tmp_path / "c", MPI.COMM_WORLD)
    with pytest.raises(ConfigError, match="cai"):
        state_index(model, "cai")


def test_regions_get_their_own_parameters(tmp_path):
    conf = conf_with(
        tmp_path,
        layers={"source": "rule", "endo_markers": ["X0"], "epi_marker": "X1"},
        regions={"endo": {"parameters": {"tau_out": 3.0}}},
    )
    model = build_cell_model(conf.cell, tmp_path / "c", MPI.COMM_WORLD)
    idx = model.module["parameter_index"]("tau_out")
    assert model.region_ids == {"mid": 0, "endo": 1, "epi": 2}
    assert model.parameters[1][idx] == pytest.approx(3.0)
    assert model.parameters[0][idx] == pytest.approx(6.0)


def test_transmural_markers_on_rectangle(tmp_path):
    conf = conf_with(
        tmp_path,
        layers={"source": "rule", "endo_markers": ["X0"], "epi_marker": "X1"},
    )
    geo = build_geometry(conf.geometry, MPI.COMM_WORLD)
    V = dolfinx.fem.functionspace(geo.mesh, ("P", 1))
    regions = build_regions(conf.cell, geo, V)
    values = set(np.unique(regions.markers.x.array).astype(int))
    all_values = set().union(*MPI.COMM_WORLD.allgather(values))
    assert all_values == {0, 1, 2}
    assert regions.ids == {"mid": 0, "endo": 1, "epi": 2}


@pytest.mark.skip_in_parallel
def test_steady_state_is_cached(tmp_path):
    conf = conf_with(tmp_path, steady_state={"num_beats": 1, "BCL": "2 ms", "dt": "0.1 ms"})
    build_cell_model(conf.cell, tmp_path / "c", MPI.COMM_WORLD)
    cached = list((tmp_path / "c" / "init_states").glob("tissue_*.npy"))
    assert len(cached) == 1


def test_steady_state_cache_key_includes_scheme(tmp_path):
    """The steady state is computed with the scheme-specific stepper (`cell.fun`), so changing
    `cell.scheme` (with everything else, including resolved parameters, identical) must not
    reuse a steady state cached under a different scheme."""
    ss = {"num_beats": 1, "BCL": "2 ms", "dt": "0.1 ms"}
    conf_default = conf_with(tmp_path, steady_state=ss)
    build_cell_model(conf_default.cell, tmp_path / "c", MPI.COMM_WORLD)
    files_default = set((tmp_path / "c" / "init_states").glob("tissue_*.npy"))
    assert len(files_default) == 1

    conf_other = conf_with(tmp_path, scheme="explicit_euler", steady_state=ss)
    build_cell_model(conf_other.cell, tmp_path / "c", MPI.COMM_WORLD)
    files_after = set((tmp_path / "c" / "init_states").glob("tissue_*.npy"))

    assert files_after != files_default
    assert len(files_after) == 2


def test_steady_state_cache_name_without_stiff_states_is_unchanged(tmp_path):
    """Steady states cached before cell.stiff_states existed must still be found."""
    ss = {"num_beats": 1, "BCL": "2 ms", "dt": "0.1 ms"}
    conf = conf_with(tmp_path, steady_state=ss)
    model = build_cell_model(conf.cell, tmp_path / "c", MPI.COMM_WORLD)
    legacy_key = json.dumps(
        {
            "ode": hashlib.sha256(conf.cell.ode_file.read_bytes()).hexdigest(),
            "scheme": conf.cell.scheme,
            "params": model.parameters[0].tolist(),
            "ss": conf.cell.steady_state.model_dump(mode="json"),
        },
        sort_keys=True,
    )
    h = hashlib.sha256(legacy_key.encode()).hexdigest()[:16]
    assert (tmp_path / "c" / "init_states" / f"tissue_{h}.npy").is_file()


def test_steady_state_cache_key_includes_stiff_states(tmp_path):
    ss = {"num_beats": 1, "BCL": "2 ms", "dt": "0.1 ms"}
    for stiff in (["h"], ["v"]):
        conf = conf_with(tmp_path, scheme="hybrid_rush_larsen", stiff_states=stiff, steady_state=ss)
        build_cell_model(conf.cell, tmp_path / "c", MPI.COMM_WORLD)
    assert len(list((tmp_path / "c" / "init_states").glob("tissue_*.npy"))) == 2


def test_malformed_ode_file_raises_config_error(tmp_path):
    """A gotranx parse failure on rank 0 (during codegen) must surface as a `ConfigError` on
    every rank, not a raw traceback (and, under MPI, not a hang on the other ranks)."""
    conf = conf_with(tmp_path)
    bad_ode = conf.cell.ode_file.parent / "bad.ode"
    if MPI.COMM_WORLD.rank == 0:
        bad_ode.write_text("this is not valid gotran syntax !!! ===")
    MPI.COMM_WORLD.barrier()
    conf = conf_with(tmp_path, ode_file=str(bad_ode))
    with pytest.raises(ConfigError):
        build_cell_model(conf.cell, tmp_path / "c_bad", MPI.COMM_WORLD)


def _two_region_geometry(tag: str = "all", markers=None):
    """Unit square with cell markers A (x < 0.5, value 1) and B (x >= 0.5, value 2).

    ``tag`` selects which of this rank's cells are tagged: ``"all"``, only ``"A"`` (so the B
    cells are uncovered) or ``"none"`` -- per rank, if the caller varies it by rank.
    """
    from beat.cli.geometry import CLIGeometry

    mesh = dolfinx.mesh.create_unit_square(MPI.COMM_WORLD, 8, 8)
    tdim = mesh.topology.dim
    imap = mesh.topology.index_map(tdim)
    cells = np.arange(imap.size_local + imap.num_ghosts, dtype=np.int32)  # incl. ghost cells
    mid = dolfinx.mesh.compute_midpoints(mesh, tdim, cells)
    values = np.where(mid[:, 0] < 0.5, 1, 2).astype(np.int32)
    keep = {"all": values > 0, "A": values == 1, "none": values < 0}[tag]
    cells, values = cells[keep], values[keep]
    cfun = dolfinx.mesh.meshtags(mesh, tdim, cells, values)
    return CLIGeometry(mesh=mesh, cfun=cfun, markers=markers or {"A": (1, tdim), "B": (2, tdim)})


def _cell_marker_conf(tmp_path, **cell):
    return conf_with(tmp_path, layers={"source": "cell_tags"}, **cell)


def test_cell_tags_name_the_regions(tmp_path):
    conf = _cell_marker_conf(tmp_path, regions={"B": {"parameters": {"tau_out": 3.0}}})
    geo = _two_region_geometry("all")
    V = dolfinx.fem.functionspace(geo.mesh, ("P", 1))
    regions = build_regions(conf.cell, geo, V)
    assert regions.ids == {"A": 0, "B": 1}
    values = set(np.unique(regions.markers.x.array).astype(int))
    assert set().union(*MPI.COMM_WORLD.allgather(values)) == {0, 1}
    model = build_cell_model(conf.cell, tmp_path / "c", MPI.COMM_WORLD, region_ids=regions.ids)
    idx = model.module["parameter_index"]("tau_out")
    assert model.parameters[1][idx] == pytest.approx(3.0)
    assert model.parameters[0][idx] == pytest.approx(6.0)


@pytest.mark.parametrize(
    "markers, match",
    [
        ({"A": (1, 2), "B": (2, 2), "C": (2, 2)}, r"\['B', 'C'\] share a tag value"),
        ({"A": (1, 2)}, r"cell tags \[2\] have no marker name"),
    ],
)
def test_ambiguous_cell_tags_are_refused(tmp_path, markers, match):
    conf = _cell_marker_conf(tmp_path)
    geo = _two_region_geometry("all", markers=markers)
    V = dolfinx.fem.functionspace(geo.mesh, ("P", 1))
    with pytest.raises(ConfigError, match=match):
        build_regions(conf.cell, geo, V)


def test_a_region_without_nodes_is_reported(tmp_path, caplog):
    conf = _cell_marker_conf(tmp_path)
    geo = _two_region_geometry("all", markers={"A": (1, 2), "B": (2, 2), "Z": (9, 2)})
    V = dolfinx.fem.functionspace(geo.mesh, ("P", 1))
    with caplog.at_level("WARNING"):
        regions = build_regions(conf.cell, geo, V)
    assert regions.ids == {"A": 0, "B": 1, "Z": 2}
    if MPI.COMM_WORLD.rank == 0:
        assert "no node is in the region(s) ['Z']" in caplog.text


def test_unknown_region_of_the_cell_tags_is_refused(tmp_path):
    conf = _cell_marker_conf(tmp_path, regions={"C": {"parameters": {"tau_out": 3.0}}})
    with pytest.raises(ConfigError, match=r"\['C'\].*\['A', 'B'\]"):
        build_cell_model(conf.cell, tmp_path / "c", MPI.COMM_WORLD, region_ids={"A": 0, "B": 1})


def test_cell_markers_uncovered_cells_error_on_every_rank(tmp_path):
    """Uncovered cells on only *some* ranks must still raise on every rank (a rank-local check
    would make only those ranks raise, and the rest deadlock in the next collective)."""
    conf = _cell_marker_conf(tmp_path)
    comm = MPI.COMM_WORLD
    # Serial: B untagged. Parallel: every rank but the last is fully covered; the last rank
    # tags none of its cells.
    if comm.size == 1:
        tag = "A"
    else:
        tag = "all" if comm.rank < comm.size - 1 else "none"
    geo = _two_region_geometry(tag)
    V = dolfinx.fem.functionspace(geo.mesh, ("P", 1))
    with pytest.raises(ConfigError, match="do not cover every cell"):
        build_regions(conf.cell, geo, V)


def test_steady_state_cache_check_is_decided_on_rank0(tmp_path, monkeypatch):
    """Whether the steady-state cache exists must be decided once (rank 0) and broadcast: a
    rank that (e.g. via NFS lag, or a concurrent job) sees a different answer must not take a
    different path around the collective broadcast."""
    from pathlib import Path

    conf = conf_with(tmp_path, steady_state={"num_beats": 1, "BCL": "2 ms", "dt": "0.1 ms"})
    first = build_cell_model(conf.cell, tmp_path / "c", MPI.COMM_WORLD)
    if MPI.COMM_WORLD.rank != 0:
        real = Path.is_file
        monkeypatch.setattr(
            Path,
            "is_file",
            lambda self: False if self.suffix == ".npy" else real(self),
        )
    again = build_cell_model(conf.cell, tmp_path / "c", MPI.COMM_WORLD)
    assert np.allclose(first.init_states[0], again.init_states[0])


def test_unknown_stiff_state_raises_config_error(tmp_path):
    conf = conf_with(tmp_path, scheme="hybrid_rush_larsen", stiff_states=["nope"])
    with pytest.raises(ConfigError, match="nope"):
        build_cell_model(conf.cell, tmp_path / "c", MPI.COMM_WORLD)


def test_stiff_states_are_part_of_the_codegen_cache_key(tmp_path):
    for stiff in (["h"], ["v"]):
        conf = conf_with(tmp_path, scheme="hybrid_rush_larsen", stiff_states=stiff)
        build_cell_model(conf.cell, tmp_path / "c", MPI.COMM_WORLD)
    assert len(list((tmp_path / "c").glob("cell_model_*.py"))) == 2


def test_codegen_cache_name_without_stiff_states_is_unchanged(tmp_path):
    """Caches written before cell.stiff_states existed must still be found."""
    conf = conf_with(tmp_path)
    build_cell_model(conf.cell, tmp_path / "c", MPI.COMM_WORLD)
    h = hashlib.sha256(conf.cell.ode_file.read_bytes() + conf.cell.scheme.encode()).hexdigest()[:16]
    assert (tmp_path / "c" / f"cell_model_{h}.py").is_file()


# --- regions from a field --------------------------------------------------------------


SS = {"num_beats": 2, "BCL": "2 ms", "dt": "0.1 ms"}
LEGEND = {"low": 0.0, "high": 1.0}
FIELD_LAYERS = {"source": "field", "field": "f"}


def _square(tmp_path, **cell):
    """(conf, geometry, V) of the unit square with ``cell.layers`` from the field ``f``."""
    from beat.cli.solvers import ode_space

    conf = conf_with(tmp_path, layers=FIELD_LAYERS, **cell)
    geo = build_geometry(conf.geometry, MPI.COMM_WORLD)
    return conf, geo, ode_space(geo.mesh)


def _field(V, fn, values=LEGEND):
    f = dolfinx.fem.Function(V)
    f.interpolate(fn)
    return Field(function=f, values=values, source="config")


def test_a_field_gives_its_legend_regions_their_steady_states(tmp_path):
    regions_conf = {"low": {"parameters": {"v_gate": 0.0}}, "high": {"parameters": {"v_gate": 1.0}}}
    conf, geo, V = _square(tmp_path, steady_state=SS, regions=regions_conf)
    field = _field(V, lambda x: np.where(x[0] > 0.5, 1.0, 0.0))
    regions = build_regions(conf.cell, geo, V, field)
    assert regions.ids == {"low": 0, "high": 1}
    x = field.function.x.array
    assert np.array_equal(regions.markers.x.array, np.where(x > 0.5, 1.0, 0.0))
    model = build_cell_model(conf.cell, tmp_path / "c", MPI.COMM_WORLD, region_ids=regions.ids)
    MPI.COMM_WORLD.barrier()
    files = sorted(p.name.split("_")[0] for p in (tmp_path / "c" / "init_states").glob("*.npy"))
    assert files == ["high", "low"]
    idx = model.module["parameter_index"]("v_gate")
    assert model.parameters[0][idx] == pytest.approx(0.0)
    assert model.parameters[1][idx] == pytest.approx(1.0)
    assert not np.allclose(model.init_states[0], model.init_states[1])


def test_a_field_without_a_legend_is_refused(tmp_path):
    conf, geo, V = _square(tmp_path)
    field = _field(V, lambda x: x[0], values=None)
    with pytest.raises(ConfigError, match=r"'f' has no legend.*\[fields.f\]"):
        build_regions(conf.cell, geo, V, field)


def test_a_legend_repeating_a_value_is_refused(tmp_path):
    conf, geo, V = _square(tmp_path)
    field = _field(V, lambda x: 0.0 * x[0], values={"a": 0.0, "b": 0.0})
    with pytest.raises(ConfigError, match="repeats a value"):
        build_regions(conf.cell, geo, V, field)


@pytest.mark.parametrize("kind", ["DG0", "quadrature", "vector"])
def test_a_region_field_must_be_scalar_p1(tmp_path, kind):
    import basix.ufl

    conf, geo, V = _square(tmp_path)
    if kind == "DG0":
        W = dolfinx.fem.functionspace(geo.mesh, ("DG", 0))
    elif kind == "vector":
        W = dolfinx.fem.functionspace(geo.mesh, ("P", 1, (2,)))
    else:
        element = basix.ufl.quadrature_element(geo.mesh.basix_cell(), value_shape=(), degree=2)
        W = dolfinx.fem.functionspace(geo.mesh, element)
    field = Field(function=dolfinx.fem.Function(W), values=LEGEND, source="config")
    with pytest.raises(ConfigError, match="'f' must be a scalar P1 field"):
        build_regions(conf.cell, geo, V, field)


def test_regions_of_a_field_are_checked_against_the_mesh(tmp_path):
    with pytest.raises(ConfigError, match="pass region_ids"):
        build_cell_model(conf_with(tmp_path, layers=FIELD_LAYERS).cell, tmp_path / "c")
    conf = conf_with(tmp_path, layers=FIELD_LAYERS, regions={"mid": {"parameters": {}}})
    with pytest.raises(ConfigError, match=r"\['mid'\]"):
        build_cell_model(conf.cell, tmp_path / "c", region_ids={"low": 0, "high": 1})


@pytest.mark.parametrize(
    "layers",
    [
        {"method": "transmural"},
        {"method": "cell_markers", "map": {"left": "A"}},
        {"method": "none"},
    ],
)
def test_the_removed_layers_method_is_refused_with_its_replacement(tmp_path, layers):
    with pytest.raises(ValueError, match="cell.layers.method was removed.*source = .rule."):
        conf_with(tmp_path, layers=layers)


def test_a_parameter_from_a_field_is_refused(tmp_path):
    with pytest.raises(ValueError, match=r"\['tau_close'\] are tables.*source = .field."):
        conf_with(tmp_path, parameters={"tau_close": {"field": "f"}})


def test_regions_need_layers(tmp_path):
    with pytest.raises(ValueError, match=r"cell.regions requires \[cell.layers\]"):
        conf_with(tmp_path, regions={"endo": {"parameters": {}}})


def test_plain_parameters_keep_their_physics_hash(tmp_path):
    """The slab template (one region, plain parameters), without its activation, hashes as in
    beat 0.17.2 (computed at e8513aa with `stimulus = []`)."""
    from beat.cli import main
    from beat.cli.overrides import load_config, physics_hash

    comm = MPI.COMM_WORLD
    cfg = tmp_path / "config.toml"
    assert main(["init", str(cfg), "--template", "slab"]) == 0  # collective, as `main` is
    if comm.rank == 0:
        without_activation(cfg)
    comm.barrier()
    literal = "ecf32c5c2c1163d2d2dbf0286a1b254de669582ec85b37a4e8293c751ec7ddb9"
    assert physics_hash(load_config(cfg, environ={})) == literal


@pytest.mark.parametrize("ode", ["dolfin", "external_operator"])
def test_the_runner_builds_regions_from_the_geometry_file(tmp_path, ode):
    """The geometry's field and its legend (a 1, b 2; every node 2.0) give the regions."""
    from test_cli_fields import _build

    from beat.cli.runner import build_simulation

    if ode == "external_operator":
        pytest.importorskip("dolfinx_external_operator")
    comm = MPI.COMM_WORLD
    tmp_path = comm.bcast(tmp_path, root=0)
    path = _build(tmp_path, "g", value=2.0)
    data = minimal_config_dict(tmp_path, box=[0.0005] * 3) if comm.rank == 0 else None
    comm.barrier()
    data = comm.bcast(data, root=0)
    data["geometry"] = {"type": "file", "path": str(path)}
    data["cell"]["layers"] = {"source": "field", "field": "celltype"}
    data["cell"]["regions"] = {"b": {"parameters": {"tau_close": 120.0}}}
    data["solver"]["ode"] = {"type": ode}
    conf = Config.model_validate(data)
    sim = build_simulation(conf, comm)
    assert sim.cell.region_ids == {"a": 0, "b": 1}
    idx = sim.cell.module["parameter_index"]("tau_close")
    assert sim.cell.parameters[1][idx] == pytest.approx(120.0)
    assert sim.cell.parameters[0][idx] != pytest.approx(120.0)
    assert np.all(sim.ode.markers.x.array == 1)
