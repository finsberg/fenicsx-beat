"""Where and when the sources of ``activation.toml`` start: cells, points and time fields."""

import logging

from mpi4py import MPI

import dolfinx
import numpy as np
import pytest
from cli_helpers import minimal_config_dict

from beat.cli.activation import field_times, random_points, source_cells
from beat.cli.config import Config, ConfigError
from beat.cli.geometry import build_geometry
from beat.cli.sources import BoxSource, PointSource, RandomEndocardialSource


def square(comm=MPI.COMM_WORLD, dx=0.25):
    conf = Config.model_validate(
        {
            "geometry": {"type": "rectangle", "lx": 1.0, "ly": 1.0, "dx": dx, "unit": "mm"},
            "cell": {"ode_file": "m.ode"},
            "solver": {"dt": "0.1 ms", "end_time": "1 ms"},
        },
    )
    return build_geometry(conf.geometry, comm)


def midpoints(geo, cells) -> np.ndarray:
    """The midpoints of ``cells`` of every rank, sorted."""
    local = dolfinx.mesh.compute_midpoints(geo.mesh, 2, cells)
    x = np.concatenate(geo.mesh.comm.allgather(local))
    return x[np.lexsort(x.T)]


def point(x, radius="0 mm"):
    return PointSource(point=x, radius=radius)


# --- the cells of a box or a point -------------------------------------------------------


def test_point_selects_cells_within_radius():
    geo = square()
    n = geo.mesh.topology.index_map(2).size_local
    everywhere = midpoints(geo, np.arange(n, dtype=np.int32))
    centre = [0.4, 0.45]
    cells = source_cells(point(centre, "0.03 cm"), geo, "mm")  # 0.3 mm
    assert cells.dtype == np.int32 and np.all(cells < n)
    distance = np.linalg.norm(everywhere[:, :2] - centre, axis=1)
    np.testing.assert_array_equal(midpoints(geo, cells), everywhere[distance <= 0.3])
    assert 1 < np.sum(distance <= 0.3) < len(distance)


# the second and the third are as near to several cells: a vertex, and the middle of an edge
@pytest.mark.parametrize("x", [[0.4, 0.45], [0.5, 0.5], [0.0, 0.0], [0.5, 0.375], [1.01, 1.01]])
def test_point_of_radius_zero_is_one_cell_on_any_number_of_ranks(x):
    geo, serial = square(), square(MPI.COMM_SELF)
    chosen = midpoints(geo, source_cells(point(x), geo, "mm"))
    assert chosen.shape == (1, 3)
    np.testing.assert_array_equal(
        chosen,
        midpoints(serial, source_cells(point(x), serial, "mm")),
    )
    n = serial.mesh.topology.index_map(2).size_local
    everywhere = midpoints(serial, np.arange(n, dtype=np.int32))
    nearest = np.linalg.norm(everywhere[:, :2] - x, axis=1).min()
    assert np.linalg.norm(chosen[0, :2] - x) == pytest.approx(nearest, rel=1e-12)


def test_point_outside_the_mesh_is_refused():
    """Review Focus 1: coordinates in the wrong unit are not snapped to the nearest cell."""
    geo = square()
    where = r"\[20(\.0)?, 20(\.0)?\].*mm.*\[0(\.0)?, 0(\.0)?\].*\[1(\.0)?, 1(\.0)?\]"
    with pytest.raises(ConfigError, match=where):
        source_cells(point([20.0, 20.0]), geo, "mm")
    # the nearest midpoint is (11/12, 5/6), 0.32 mm away; a cell's diameter is 0.35 mm
    source_cells(point([1.2, 1.0]), geo, "mm")
    with pytest.raises(ConfigError, match="mm"):
        source_cells(point([1.4, 1.0]), geo, "mm")
    source_cells(point([1.4, 1.0], "0.2 mm"), geo, "mm")  # the radius counts


def test_box_without_a_cell_is_refused():
    geo = square()
    # between the vertices: it overlaps cells but holds none
    for box in (BoxSource(min=[5, 5], max=[6, 6]), BoxSource(min=[0.3, 0.3], max=[0.4, 0.4])):
        with pytest.raises(ConfigError, match=r"no cell.*mm.*\[0.*\[1"):
            source_cells(box, geo, "mm")


def test_box_selects_the_cells_wholly_inside():
    geo = square()
    cells = source_cells(BoxSource(min=[0, 0], max=[0.5, 0.3]), geo, "mm")
    assert np.all(cells < geo.mesh.topology.index_map(2).size_local)
    x = midpoints(geo, cells)
    assert len(x) == 4  # two squares of 0.25, each two triangles
    assert np.all((x[:, 0] < 0.5) & (x[:, 1] < 0.25))


def test_coordinates_as_many_as_the_mesh_has():
    geo = square()
    for source in (point([0.0]), BoxSource(min=[0, 0, 0], max=[1, 1, 1])):
        with pytest.raises(ConfigError, match="2 coordinates"):
            source_cells(source, geo, "mm")


# --- random endocardial points -----------------------------------------------------------


def test_random_points_are_the_same_on_every_rank():
    geo = square()
    source = RandomEndocardialSource(
        markers=["X0", "Y0"],
        num_points=5,
        seed=2,
        delay_range=("1 ms", "3 ms"),
    )
    chosen = random_points(source, geo)
    comm = geo.mesh.comm
    assert chosen.points.shape == (5, 3)
    assert np.all((chosen.delays_ms >= 1.0) & (chosen.delays_ms <= 3.0))
    for array in (chosen.points, chosen.delays_ms):
        np.testing.assert_array_equal(array, comm.bcast(array, root=0))
    # each point is the midpoint of a facet that one rank owns
    mine = np.flatnonzero(chosen.facets >= 0)
    facets = chosen.facets[mine]
    np.testing.assert_array_equal(
        dolfinx.mesh.compute_midpoints(geo.mesh, 1, facets),
        chosen.points[mine],
    )
    assert sorted(np.concatenate(comm.allgather(mine))) == [0, 1, 2, 3, 4]
    tagged = np.concatenate([geo.ffun.find(geo.markers[m][0]) for m in ("X0", "Y0")])
    assert np.isin(facets, tagged).all()


# --- a field of times -------------------------------------------------------------------


def with_field(tmp_path, times, info=None, element=("Lagrange", 1)):
    conf = Config.model_validate(minimal_config_dict(tmp_path))
    geo = build_geometry(conf.geometry, MPI.COMM_WORLD)
    f = dolfinx.fem.Function(dolfinx.fem.functionspace(geo.mesh, element), name="t_a")
    f.interpolate(times)
    geo.additional_data["t_a"] = f
    geo.additional_data_info["t_a"] = info or {}
    return conf, geo


@pytest.mark.parametrize(("unit", "factor"), [("s", 1000.0), ("ms", 1.0), ("us", 1e-3)])
def test_field_unit_is_applied(tmp_path, unit, factor):
    conf, geo = with_field(tmp_path, lambda x: 0.005 * x[0], {"unit": unit})
    before = geo.additional_data["t_a"].x.array.copy()
    times = field_times("t_a", conf, geo, MPI.COMM_WORLD)
    x = times.function_space.tabulate_dof_coordinates()[:, 0]
    np.testing.assert_allclose(times.x.array, factor * 0.005 * x, rtol=1e-12, atol=1e-15)
    np.testing.assert_array_equal(geo.additional_data["t_a"].x.array, before)


def test_field_table_unit_is_applied(tmp_path, monkeypatch):
    """The unit of a [fields.<name>] table, whose file is read by cardiac-geometriesx."""
    import cardiac_geometries.convert

    conf, geo = with_field(tmp_path, lambda x: x[0])
    data = minimal_config_dict(
        tmp_path,
        fields={"lat": {"file": "f.h5", "name": "LAT", "element": "P_1", "unit": "s"}},
    )
    conf = Config.model_validate(data)
    f = geo.additional_data["t_a"]
    monkeypatch.setattr(cardiac_geometries.convert, "read_field", lambda *args: f)
    times = field_times("lat", conf, geo, MPI.COMM_WORLD)
    np.testing.assert_allclose(times.x.array, 1000 * f.x.array, rtol=1e-12)


def test_field_without_a_unit_is_ms(tmp_path, caplog):
    conf, geo = with_field(tmp_path, lambda x: 5 * x[0])
    with caplog.at_level(logging.INFO, logger="beat.cli.activation"):
        times = field_times("t_a", conf, geo, MPI.COMM_WORLD)
    np.testing.assert_array_equal(times.x.array, geo.additional_data["t_a"].x.array)
    assert "'t_a' has no unit" in caplog.text and "ms" in caplog.text


@pytest.mark.parametrize("unit", ["mV", "banana"])
def test_field_of_another_unit_is_refused(tmp_path, unit):
    conf, geo = with_field(tmp_path, lambda x: x[0], {"unit": unit})
    with pytest.raises(ConfigError, match=f"'t_a'.*'{unit}'.*time"):
        field_times("t_a", conf, geo, MPI.COMM_WORLD)


def test_field_of_times_must_be_scalar_p1(tmp_path):
    conf, geo = with_field(tmp_path, lambda x: x[0], {"unit": "ms"}, element=("DG", 0))
    with pytest.raises(ConfigError, match="'t_a' must be a scalar P1 field"):
        field_times("t_a", conf, geo, MPI.COMM_WORLD)


def test_field_keeps_its_non_finite_nodes_to_themselves(tmp_path):
    conf, geo = with_field(tmp_path, lambda x: np.where(x[0] > 0.6, np.inf, x[0]), {"unit": "s"})
    times = field_times("t_a", conf, geo, MPI.COMM_WORLD)
    x = times.function_space.tabulate_dof_coordinates()[:, 0]
    np.testing.assert_array_equal(np.isfinite(times.x.array), x <= 0.6)
