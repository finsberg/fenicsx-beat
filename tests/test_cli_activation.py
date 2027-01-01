"""Where and when the sources of ``[activation]`` start: cells, points and time fields."""

import dataclasses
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
import ufl
from cli_helpers import in_input_order, minimal_config_dict

import beat.cli.activation as activation
from beat.activation_sequence import EndocardialActivation
from beat.cli import TEMPLATES_DIR
from beat.cli.activation import (
    ACTIVATION_TIME,
    CellStimulus,
    cell_stimulus,
    eikonal_times,
    endocardial_name,
    ensure_prepared,
    field_times,
    fingerprint,
    needs_preparing,
    prepared_path,
    prescribed_parameters,
    random_points,
    read_prepared,
    seed_times,
    source_cells,
)
from beat.cli.cellmodel import build_cell_model
from beat.cli.config import (
    BoxSource,
    Config,
    ConfigError,
    PointSource,
    RandomEndocardialSource,
    ms,
)
from beat.cli.geometry import CLIGeometry, build_geometry
from beat.cli.runner import _load_restart, build_simulation, read_restart_meta, run
from beat.cli.sources import Recipe, config_recipe, load_recipe
from beat.cli.stimulus import build_stimuli
from beat.stimulation import generate_random_activation
from beat.units import ureg

# Many of these build ToR-ORd again and again
pytestmark = pytest.mark.usefixtures("shared_cell_models")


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


# --- activation times ---------------------------------------------------------------------


def assert_same(actual, desired, rtol=0.0, atol=0.0):
    """The arrays agree on every rank (exactly, by default). A difference on one rank fails the
    test on all of them: on that rank alone the others would wait for it in the next collective."""
    error = None
    try:
        np.testing.assert_allclose(1.0 * actual, 1.0 * desired, rtol=rtol, atol=atol)
    except AssertionError as e:
        error = str(e)
    errors = [e for e in MPI.COMM_WORLD.allgather(error) if e is not None]
    assert not errors, errors[0]


SPEED = {"velocity": {"fibre": "0.6 mm/ms"}}


def eikonal_conf(geometry, **activation):
    return Config.model_validate(
        {
            "geometry": geometry,
            "cell": {"ode_file": "m.ode"},
            "activation": {"file": "activation.toml", "method": "eikonal", **activation},
            "solver": {"dt": "0.1 ms", "end_time": "1 ms"},
        },
    )


def square_conf(dx=0.25, **activation):
    square = {"type": "rectangle", "lx": 1.0, "ly": 1.0, "dx": dx, "unit": "mm"}
    return eikonal_conf(square, **activation)


def slab_conf(**fibers):
    slab = {"type": "box_slab", "lx": 1.0, "ly": 1.0, "lz": 1.0, "dx": 0.5, "unit": "mm"}
    return eikonal_conf({**slab, "fibers": fibers} if fibers else slab)


def recipe_of(*sources, **eikonal):
    return Recipe.model_validate({"source": list(sources), "eikonal": {**SPEED, **eikonal}})


def solve(conf, *sources, geo=None, unit="mm", **eikonal):
    """The eikonal times of ``sources`` and the coordinates of their dofs."""
    geo = geo or build_geometry(conf.geometry, MPI.COMM_WORLD)
    times = eikonal_times(recipe_of(*sources, **eikonal), conf, geo, unit)
    return times.x.array.copy(), times.function_space.tabulate_dof_coordinates()


def box(lo, hi, time="0 ms"):
    return {"type": "box", "min": lo, "max": hi, "time": time}


def test_eikonal_from_a_box_is_exact_on_a_line():
    """A plane wave: the box spans the height of the square."""
    t, x = solve(square_conf(), box([0, 0], [0.25, 1], "2 ms"), latency="1.5 ms")
    expected = 2 + 1.5 + np.maximum(x[:, 0] - 0.25, 0) / 0.6
    assert_same(t, expected, atol=1e-10)


def test_eikonal_is_refused_on_a_line_mesh():
    conf = eikonal_conf({"type": "interval", "length": 1.0, "dx": 0.25, "unit": "mm"})
    with pytest.raises(ConfigError, match=r"geometry.*interval.*2-D or 3-D"):
        solve(conf, box([0], [0.25]))


def global_values(f):
    """The dofs' coordinates and values on every rank's owned part, on every rank."""
    n = f.function_space.dofmap.index_map.size_local
    comm = f.function_space.mesh.comm
    x = np.concatenate(comm.allgather(f.function_space.tabulate_dof_coordinates()[:n]))
    return x, np.concatenate(comm.allgather(f.x.array[:n]))


@pytest.mark.parametrize(
    ("source", "seeds"),
    [
        (box([0, 0], [0.5, 0.25]), lambda x: (x[:, 0] < 0.51) & (x[:, 1] < 0.26)),
        # the cell with the nearest midpoint, (1/12, 1/6)
        ({"type": "point", "point": [0.08, 0.17]}, [[0, 0], [0, 0.25], [0.25, 0.25]]),
        ({"type": "marker", "marker": "X1"}, lambda x: x[:, 0] > 0.99),
        ({"type": "marker", "marker": "SCAR"}, lambda x: x[:, 0] > 0.49),
    ],
    ids=["box", "point", "facets", "cells"],
)
def test_eikonal_seeds_each_source_type(source, seeds):
    conf = square_conf()
    geo = with_scar(build_geometry(conf.geometry, MPI.COMM_WORLD))
    recipe = recipe_of({**source, "time": "3 ms"})
    times = seed_times(recipe.source[0], conf, geo, "mm")
    x, t = global_values(times)
    if callable(seeds):
        expected = seeds(x)
    else:
        expected = np.min([np.linalg.norm(x[:, :2] - s, axis=1) for s in seeds], axis=0) < 1e-12
    assert_same(t, np.where(expected, 3.0, np.inf))
    # ghosts too
    before = times.x.array.copy()
    times.x.scatter_forward()
    assert_same(times.x.array, before)
    # and the solve starts there: the earliest vertices are the seeds
    _, t_a = global_values(eikonal_times(recipe, conf, geo, "mm"))
    assert_same(t_a == t_a.min(), expected)
    assert t_a.min() == 3.0


def with_scar(geo, where=lambda x: x[0] >= 0.5 - 1e-12):
    scar = dolfinx.mesh.locate_entities(geo.mesh, 2, where)
    geo.cfun = dolfinx.mesh.meshtags(geo.mesh, 2, scar, np.full(len(scar), 7, dtype=np.int32))
    geo.markers["SCAR"] = (7, 2)
    return geo


def test_eikonal_seeds_random_points_with_their_delays():
    conf = square_conf()
    geo = build_geometry(conf.geometry, MPI.COMM_WORLD)
    source = RandomEndocardialSource(
        markers=["X0"],
        num_points=2,
        seed=3,
        delay_range=("1 ms", "2 ms"),
        time="10 ms",
        tol=1e-9,  # no cell's midpoint
    )
    x, t = global_values(seed_times(source, conf, geo, "mm"))
    chosen = random_points(source, geo)
    expected = np.full(len(x), np.inf)
    for p, delay in zip(chosen.points, chosen.delays_ms):  # the two vertices of each facet
        near = np.linalg.norm(x - p, axis=1) < 0.125 + 1e-12
        assert near.sum() == 2
        expected[near] = np.minimum(expected[near], 10 + delay)
    assert_same(t, expected, rtol=1e-14)


def test_eikonal_seeds_the_cells_the_stimulus_would_fire():
    """The same `tol` selects the same cells under both methods, each at its point's delay."""
    conf = square_conf(dx=0.125)
    geo = build_geometry(conf.geometry, MPI.COMM_WORLD)
    source = RandomEndocardialSource(
        markers=["X0"],
        num_points=2,
        seed=3,
        delay_range=("1 ms", "2 ms"),
        tol=0.2,
    )
    seeds = seed_times(source, conf, geo, "mm")
    V = seeds.function_space
    chosen = random_points(source, geo)
    n = geo.mesh.topology.index_map(2).size_local
    everywhere = dolfinx.mesh.compute_midpoints(geo.mesh, 2, np.arange(n, dtype=np.int32))
    vertices = V.tabulate_dof_coordinates()
    x, t = global_values(seeds)
    expected = np.full(len(x), np.inf)
    cells = 0
    for p, delay in zip(chosen.points, chosen.delays_ms):
        stimulated = generate_random_activation(  # as the stimulus has it: on, at any time
            geo.mesh,
            dolfinx.fem.Constant(geo.mesh, float(delay) + 0.5),
            points=p[None, :],
            delays=np.array([delay]),
            stim_start=0.0,
            stim_duration=1.0,
            stim_amplitude=1.0,
            tol=0.2,
        )
        W = dolfinx.fem.functionspace(geo.mesh, ("DG", 0))
        on = dolfinx.fem.Function(W)
        on.interpolate(dolfinx.fem.Expression(stimulated, W.element.interpolation_points))
        fired = np.flatnonzero(on.x.array[:n] > 0)
        np.testing.assert_array_equal(
            fired,
            np.flatnonzero(np.all(np.abs(everywhere - p) <= 0.2, axis=1)),
        )
        cells += len(fired)
        mine = vertices[np.unique(V.dofmap.list[fired])]
        for vertex in np.concatenate(MPI.COMM_WORLD.allgather(mine)):
            at = np.linalg.norm(x - vertex, axis=1) < 1e-12
            expected[at] = np.minimum(expected[at], delay)
    assert MPI.COMM_WORLD.allreduce(cells) > 4
    assert_same(t, expected, rtol=1e-14)


def test_a_tol_as_large_as_the_mesh_warns(caplog):
    """The default 1.0 on a mesh in metres: every point selects every cell."""
    geo = square()
    source = {"markers": ["X0"], "num_points": 2}
    with caplog.at_level(logging.WARNING):
        random_points(RandomEndocardialSource(**source, tol=0.9), geo)
        assert "tol" not in caplog.text
        random_points(RandomEndocardialSource(**source), geo)
    assert "whole mesh at once: its tol, 1, " in caplog.text


@pytest.mark.parametrize("late", ["0 ms", "0.2 ms", "5 ms"])
def test_eikonal_of_two_sources_is_their_minimum(late):
    """Also where the wave of the first passes the second before it starts (5 ms)."""
    conf = square_conf(dx=0.125)
    geo = build_geometry(conf.geometry, MPI.COMM_WORLD)
    a, b = box([0, 0], [0.25, 0.25]), box([0.75, 0.5], [1, 1], late)
    both, _ = solve(conf, a, b, geo=geo)
    first, _ = solve(conf, a, geo=geo)
    second, _ = solve(conf, b, geo=geo)
    assert_same(both, np.minimum(first, second), atol=1e-6)
    if late == "5 ms":  # the second box is activated by the first wave
        assert_same(both, first, atol=1e-6)


def test_a_part_no_source_reaches_is_refused():
    conf = square_conf()
    geo = build_geometry(conf.geometry, MPI.COMM_WORLD)
    apart = dolfinx.mesh.locate_entities(geo.mesh, 2, lambda x: x[0] <= 0.25 + 1e-12)
    far = dolfinx.mesh.locate_entities(geo.mesh, 2, lambda x: x[0] >= 0.5 - 1e-12)
    cells = np.unique(np.concatenate([apart, far])).astype(np.int32)
    geo = CLIGeometry(mesh=dolfinx.mesh.create_submesh(geo.mesh, 2, cells)[0])
    left, right = box([0, 0], [0.25, 1]), box([0.5, 0], [1, 1])
    with pytest.raises(ConfigError, match=r"15 vertices.*no source reaches"):
        solve(conf, left, geo=geo)
    t, _ = solve(conf, left, right, geo=geo)  # each source reaches its own part
    assert_same(t, 0 * t)


def test_empty_marker_is_refused():
    conf = square_conf()
    geo = with_scar(build_geometry(conf.geometry, MPI.COMM_WORLD), lambda x: x[0] > 5)
    geo.markers["NOWHERE"] = (99, 1)
    for name in ("SCAR", "NOWHERE"):
        with pytest.raises(ConfigError, match=rf"source\.0 \(marker\).*'{name}'.*no "):
            solve(conf, {"type": "marker", "marker": name}, geo=geo)


# --- velocities ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fibers", "velocity", "message"),
    [
        ({"type": "axis", "direction": "x"}, {}, r"eikonal\.velocity\.sheet"),
        (
            {"type": "axis", "direction": "x"},
            {"sheet": "0.4 mm/ms", "normal": "0.2 mm/ms"},
            r"normal.*sheets",
        ),
        ({"type": "isotropic"}, {"sheet": "0.4 mm/ms"}, r"sheet.*isotropic"),
        ({"type": "isotropic"}, {"normal": "0.4 mm/ms"}, r"normal.*isotropic"),
    ],
)
def test_velocity_refusals(fibers, velocity, message):
    source = box([0, 0, 0], [0.5, 1, 1])
    with pytest.raises(ConfigError, match=message):
        solve(slab_conf(**fibers), source, velocity={"fibre": "0.6 mm/ms", **velocity})


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize(
    ("fibers", "velocity", "speeds"),
    [
        ({"direction": "x"}, {"sheet": 0.3}, (0.6, 0.3, 0.3)),
        ({"direction": "x", "sheet": "z"}, {"sheet": 0.3, "normal": 0.2}, (0.6, 0.2, 0.3)),
        ({"direction": "x", "sheet": "z"}, {"sheet": 0.3}, (0.6, 0.3, 0.3)),
    ],
    ids=["no sheets", "sheets", "default normal"],
)
def test_velocities_follow_the_fibres(fibers, velocity, speeds, axis):
    """A plane wave along each axis travels at the velocity of the direction it is."""
    hi = [1.0, 1.0, 1.0]
    hi[axis] = 0.5
    conf = slab_conf(type="axis", **fibers)
    t, x = solve(conf, box([0, 0, 0], hi), velocity={"fibre": 0.6, **velocity})
    expected = np.maximum(x[:, axis] - 0.5, 0) / speeds[axis]
    assert_same(t, expected, atol=1e-10)


def test_a_missing_sheet_normal_is_across_the_fibres_and_sheets():
    """With fibres along no axis: the times are those of the given normal."""
    conf = slab_conf(type="from_geometry")
    mesh = build_geometry(conf.geometry, MPI.COMM_WORLD).mesh
    V = dolfinx.fem.functionspace(mesh, ("DG", 0, (3,)))

    def constant(direction):
        f = dolfinx.fem.Function(V)
        f.x.array[:] = np.tile(direction, f.x.array.size // 3)
        return f

    fibre, sheet = np.array([1.0, 2.0, 2.0]) / 3, np.array([2.0, 1.0, -2.0]) / 3
    f0, s0, n0 = (constant(d) for d in (fibre, sheet, np.cross(fibre, sheet)))
    source = box([0, 0, 0], [0.5, 0.5, 0.5])
    velocity = {"fibre": 0.6, "sheet": 0.3, "normal": 0.15}

    def times(**directions):
        geo = CLIGeometry(mesh=mesh, markers={}, f0=f0, **directions)
        return solve(conf, source, geo=geo, velocity=velocity)[0]

    given = times(s0=s0, n0=n0)
    assert_same(times(s0=s0), given, atol=1e-10)
    swapped = np.abs(times(s0=n0, n0=s0) - given).max(initial=0.0)
    assert MPI.COMM_WORLD.allreduce(float(swapped), op=MPI.MAX) > 0.5


def test_velocities_on_a_flat_mesh():
    """In 2-D the sheet velocity is the one across the fibres, and there is no normal."""
    square = {"type": "rectangle", "lx": 1.0, "ly": 1.0, "dx": 0.25, "unit": "mm"}
    conf = eikonal_conf({**square, "fibers": {"type": "axis", "direction": "x"}})
    t, x = solve(conf, box([0, 0], [1, 0.25]), velocity={"fibre": 0.6, "sheet": 0.3})
    assert_same(t, np.maximum(x[:, 1] - 0.25, 0) / 0.3, atol=1e-10)
    with pytest.raises(ConfigError, match=r"velocity\.normal.*2-D"):
        solve(conf, box([0, 0], [1, 0.25]), velocity={"fibre": 0.6, "sheet": 0.3, "normal": 0.2})


# --- durrer -------------------------------------------------------------------------------

ANTERIOR = [0.0, 5.0, 0.0]


@pytest.fixture(scope="module")
def biv(tmp_path_factory):
    folder = MPI.COMM_WORLD.bcast(tmp_path_factory.mktemp("biv"), root=0)
    conf = eikonal_conf(
        {
            "type": "biv_ellipsoid",
            "char_length": 0.7,
            "unit": "cm",
            "folder": str(folder),
            "fibers": {"type": "isotropic"},
        },
    )
    return conf, build_geometry(conf.geometry, MPI.COMM_WORLD)


def durrer(**over):
    return {"type": "durrer", "anterior": {"point": ANTERIOR}, **over}


def with_region(geo, name, inside):
    """``geo`` with the cells whose midpoint is ``inside`` as the cell region ``name``."""
    tdim = geo.mesh.topology.dim
    imap = geo.mesh.topology.index_map(tdim)
    cells = np.arange(imap.size_local + imap.num_ghosts, dtype=np.int32)
    cells = cells[inside(dolfinx.mesh.compute_midpoints(geo.mesh, tdim, cells))]
    cfun = dolfinx.mesh.meshtags(geo.mesh, tdim, cells, np.full(len(cells), 77, dtype=np.int32))
    return dataclasses.replace(geo, cfun=cfun, markers={**geo.markers, name: (77, tdim)})


def test_durrer_times_match_the_library(biv):
    conf, geo = biv
    t, _ = solve(conf, durrer(velocity="1.5 mm/ms"), geo=geo, unit="cm")
    library = EndocardialActivation.from_geometry(
        geo,
        mesh_unit="cm",
        anterior_point=ANTERIOR,
        conduction_velocity=ureg.Quantity(1.5, "mm/ms"),
    )
    directions = [dolfinx.fem.Constant(geo.mesh, e) for e in np.eye(3)]
    expected = library.volume_activation_times([ureg.Quantity(0.6, "mm/ms")] * 3, directions)
    assert_same(t, expected.x.array)


def test_durrer_reads_old_and_standard_marker_names(biv):
    conf, geo = biv
    assert {"LV", "RV"} <= set(geo.markers)
    new = {{"LV": "LV_ENDO", "RV": "RV_ENDO"}.get(k, k): v for k, v in geo.markers.items()}
    new["RV"] = (1, 3)  # the AHA segment, a cell marker
    renamed = dataclasses.replace(geo, markers=new)
    old_names, _ = solve(conf, durrer(), geo=geo, unit="cm")
    new_names, _ = solve(conf, durrer(), geo=renamed, unit="cm")
    assert_same(old_names, new_names)


@pytest.mark.parametrize("name", ["RV", "EPI", "BASE"])
def test_durrer_lists_the_markers_it_misses(biv, name):
    conf, geo = biv
    markers = {k: v for k, v in geo.markers.items() if k != name}
    with pytest.raises(ConfigError, match=rf"source\.0 \(durrer\).*{name}"):
        solve(conf, durrer(), geo=dataclasses.replace(geo, markers=markers), unit="cm")


def test_durrer_leaves_out_valve_facets(biv):
    conf, geo = biv
    # a slice of the LV's free wall, well below max_height
    valve = with_region(geo, "MITRAL_VALVE", lambda x: (x[:, 0] < -1) & (np.abs(x[:, 2] + 1) < 1))
    cells = valve.cfun.indices
    stimulated = {}
    for selected in ("myocardium", "all"):
        source = recipe_of(durrer(cells=selected)).source[0]
        times = activation.durrer_activation(source, valve, "cm").cell_activation_times
        finite = np.isfinite(times.x.array[times.function_space.dofmap.list[cells, 0]])
        stimulated[selected] = geo.mesh.comm.allreduce(int(finite.sum()), op=MPI.SUM)
    assert stimulated["myocardium"] == 0
    assert stimulated["all"] > 0


def test_only_the_facets_of_no_myocardium_cell_are_left_out(biv):
    """Whichever rank has the cell: in parallel the valve is rank 0's part, so the myocardium cell
    of a facet between the two is on another rank than its valve cell."""
    _, geo = biv
    comm, mesh = geo.mesh.comm, geo.mesh
    valve = with_region(
        geo,
        "AORTIC_VALVE",
        lambda x: x[:, 2] > -1 if comm.size == 1 else np.full(len(x), comm.rank == 0),
    )
    mesh.topology.create_connectivity(2, 3)
    imap = mesh.topology.index_map(2)
    facets = np.arange(imap.size_local + imap.num_ghosts, dtype=np.int32)
    every = dolfinx.mesh.meshtags(mesh, 2, facets, np.full(len(facets), 1, dtype=np.int32))
    kept = activation._myocardial_facet_tags(dataclasses.replace(valve, ffun=every), [1])
    # the regions of each facet's cells, of every rank, by its midpoint
    f_to_c = mesh.topology.connectivity(2, 3)
    names = [tuple(x) for x in np.round(dolfinx.mesh.compute_midpoints(mesh, 2, facets), 8) + 0.0]
    mine = {n: set(np.isin(f_to_c.links(f), valve.cfun.indices)) for n, f in zip(names, facets)}
    is_valve = {}
    for part in comm.allgather(mine):
        for name, regions in part.items():
            is_valve.setdefault(name, set()).update(regions)
    assert {frozenset(r) for r in is_valve.values()} == {
        frozenset({True}),
        frozenset({False}),
        frozenset({True, False}),
    }
    expected = np.array([False in is_valve[name] for name in names])
    assert_same(np.isin(facets, kept.indices), expected)


def test_a_facet_marker_with_a_valve_name_is_not_a_region(biv):
    """Its value may be that of any cell region."""
    conf, geo = biv
    value = geo.markers["Myocardium"][0]
    named = dataclasses.replace(geo, markers={**geo.markers, "MITRAL_VALVE": (value, 2)})
    expected, _ = solve(conf, durrer(), geo=geo, unit="cm")
    times, _ = solve(conf, durrer(), geo=named, unit="cm")
    assert_same(times, expected)


def test_endocardium_around_a_blood_pool_keeps_its_times():
    """Two cavities in a block, meshed as the region Bath: their endocardium is inside the mesh."""
    mesh = dolfinx.mesh.create_box(
        MPI.COMM_WORLD,
        [[-2.0, -2.0, 0.0], [4.0, 2.0, 3.0]],
        [12, 8, 6],
        ghost_mode=dolfinx.mesh.GhostMode.none,
    )
    cavities = {"LV_ENDO": (-1.0, 1.0), "RV_ENDO": (2.0, 3.0)}  # in x; |y| < 1 and z > 1

    def inside(x, name):
        lo, hi = cavities[name]
        return (
            (x[0] > lo - 1e-9) & (x[0] < hi + 1e-9) & (np.abs(x[1]) < 1 + 1e-9) & (x[2] > 1 - 1e-9)
        )

    def wall(name):
        planes = [(0, cavities[name][0]), (0, cavities[name][1]), (1, -1.0), (1, 1.0), (2, 1.0)]
        return np.concatenate(
            [
                dolfinx.mesh.locate_entities(
                    mesh,
                    2,
                    lambda x: inside(x, name) & np.isclose(x[axis], at),
                )
                for axis, at in planes
            ],
        )

    surfaces = {name: wall(name) for name in cavities}
    surfaces["BASE"] = dolfinx.mesh.locate_entities_boundary(mesh, 2, lambda x: np.isclose(x[2], 3))
    outside = dolfinx.mesh.locate_entities_boundary(mesh, 2, lambda x: np.full(x.shape[1], True))
    surfaces["EPI"] = np.setdiff1d(outside, surfaces["BASE"])
    facets = np.concatenate(list(surfaces.values())).astype(np.int32)
    values = np.repeat([1, 2, 3, 4], [len(f) for f in surfaces.values()]).astype(np.int32)
    order = np.argsort(facets)
    geo = CLIGeometry(
        mesh=mesh,
        ffun=dolfinx.mesh.meshtags(mesh, 2, facets[order], values[order]),
        markers={name: (i + 1, 2) for i, name in enumerate(surfaces)},
    )
    bath = with_region(geo, "Bath", lambda x: inside(x.T, "LV_ENDO") | inside(x.T, "RV_ENDO"))
    source = recipe_of(durrer(anterior={"point": [0.0, 9.0, 0.0]})).source[0]
    expected = activation.durrer_activation(source, geo, "cm").activation_times
    times = activation.durrer_activation(source, bath, "cm").activation_times
    assert_same(times.x.array, expected.x.array)
    assert mesh.comm.allreduce(int(np.isfinite(times.x.array).sum())) > 50


@pytest.mark.parametrize("name", ["LV", "RV"])
def test_an_endocardium_of_valves_only_is_refused(biv, name):
    conf, geo = biv
    # the ventricle's own cells: every cell with a facet on its endocardium
    geo.mesh.topology.create_connectivity(2, 3)
    f_to_c = geo.mesh.topology.connectivity(2, 3)
    facets = geo.ffun.find(geo.markers[name][0])
    cells = np.unique([c for f in facets for c in f_to_c.links(f)]).astype(np.int32)
    cfun = dolfinx.mesh.meshtags(geo.mesh, 3, cells, np.full(len(cells), 77, dtype=np.int32))
    markers = {**geo.markers, "MITRAL_VALVE": (77, 3)}
    valves = dataclasses.replace(geo, cfun=cfun, markers=markers)
    with pytest.raises(ConfigError, match=rf'source\.0 \(durrer\).*{name}.*cells = "all"'):
        solve(conf, durrer(), geo=valves, unit="cm")


def test_anterior_region_is_its_volume_centroid(biv):
    conf, geo = biv
    marked = with_region(geo, "PULMONARY_VALVE", lambda x: (x[:, 1] > 1) & (x[:, 2] > 0))
    mesh, cells = geo.mesh, marked.cfun.indices
    cells = cells[cells < mesh.topology.index_map(3).size_local]
    corners = mesh.geometry.x[dolfinx.mesh.entities_to_geometry(mesh, 3, cells)]
    volumes = np.abs(np.linalg.det(corners[:, 1:] - corners[:, :1]))
    moment = mesh.comm.allreduce((volumes[:, None] * corners.mean(axis=1)).sum(axis=0))
    centroid = moment / mesh.comm.allreduce(volumes.sum())
    region = durrer(anterior={"region": "PULMONARY_VALVE"})
    source = recipe_of(region).source[0]
    assert_same(
        activation._anterior_point(source, marked),
        centroid,
        rtol=1e-12,
        atol=1e-12,
    )
    by_region, _ = solve(conf, region, geo=marked, unit="cm")
    by_point, _ = solve(
        conf,
        durrer(anterior={"point": centroid.tolist()}),
        geo=marked,
        unit="cm",
    )
    assert_same(by_region, by_point)
    # on the other side the wave is another one
    behind, _ = solve(conf, durrer(anterior={"point": [0, -5, 0]}), geo=marked, unit="cm")
    assert mesh.comm.allreduce(bool(np.any(np.abs(behind - by_point) > 0.1)), op=MPI.LOR)


def test_an_unknown_anterior_region_lists_the_cell_markers(biv):
    conf, geo = biv
    marked = with_region(geo, "TRICUSPID_VALVE", lambda x: x[:, 2] > 0)
    for name in ("nope", "EPI"):  # EPI is a facet marker
        with pytest.raises(ConfigError, match=rf"'{name}'.*\['Myocardium', 'TRICUSPID_VALVE'\]"):
            solve(conf, durrer(anterior={"region": name}), geo=marked, unit="cm")


# --- activation.h5 ------------------------------------------------------------------------


@pytest.fixture
def shared(tmp_path):
    return MPI.COMM_WORLD.bcast(tmp_path, root=0)


def write(path: Path, data) -> None:
    """Write ``data`` (a TOML table, or text) on rank 0."""
    if MPI.COMM_WORLD.rank == 0:
        path.write_text(data if isinstance(data, str) else toml.dumps(data))
    MPI.COMM_WORLD.barrier()


def prepared_case(folder, *sources, velocity=0.6, method="eikonal", geometry=None):
    """A config whose recipe, ``folder/activation.toml``, holds ``sources``."""
    path = folder / "activation.toml"
    sources = sources or (box([0.0, 0.0], [0.25, 1.0]),)
    write(path, {"source": list(sources), "eikonal": {"velocity": {"fibre": velocity}}})
    square = {"type": "rectangle", "lx": 1.0, "ly": 1.0, "dx": 0.25, "unit": "mm"}
    return eikonal_conf(geometry or square, file=str(path), method=method)


def prepare(conf, comm=MPI.COMM_WORLD, geo=None, prepare=True):
    geo = geo or build_geometry(conf.geometry, comm)
    return ensure_prepared(conf, load_recipe(conf.activation.file), geo, comm, prepare=prepare)


def test_prepared_path_is_beside_the_recipe():
    fingerprint = "0123456789abcdef" * 4
    for name in ("activation", "a-re", "a.b"):
        conf = square_conf(file=f"case/{name}.toml")
        assert prepared_path(conf, fingerprint) == Path(f"case/{name}-0123456789abcdef.h5")


def prepared_files(folder):
    """The names of the files prepared beside ``folder/activation.toml``."""
    return sorted(p.name for p in folder.glob("activation-*.h5"))


def test_configs_that_share_a_recipe_keep_their_own_times(shared):
    """Review: another mesh or method must not replace the times of the first config."""
    coarse = prepared_case(shared)
    data = coarse.model_dump(mode="json")
    data["geometry"]["dx"] = 0.125
    fine = Config.model_validate(data)
    first = prepare(coarse)
    second = prepare(fine)
    assert first.path != second.path
    assert first.path.parent == second.path.parent == shared
    assert prepared_files(shared) == sorted([first.path.name, second.path.name])
    # both still up to date: neither is computed again, or refused by --no-prepare
    assert prepare(coarse, prepare=False) == first
    assert prepare(fine, prepare=False) == second


def inline_case(folder, *sources, speed=0.6, method="eikonal"):
    """A config with ``sources`` in it, and its results in ``folder/output``."""
    data = square_conf(method=method).model_dump(mode="json")
    data["activation"] |= {"file": None, "source": list(sources), "eikonal": None}
    data["activation"]["eikonal"] = {"velocity": {"fibre": speed}}
    data["output"] = {"folder": str(folder / "output")}
    return Config.model_validate(data)


def test_times_of_sources_in_the_config_are_kept_in_the_output_folder(shared):
    """Each set of sources under its own name, so that the runs of a sweep that share a folder
    do not replace each other's."""
    geo = square()
    source = box([0.0, 0.0], [0.25, 1.0])
    kept = {}
    for speed in (0.6, 0.3):
        conf = inline_case(shared, source, speed=speed)
        recipe = config_recipe(conf)
        prepared = ensure_prepared(conf, recipe, geo, MPI.COMM_WORLD, prepare=True)
        assert prepared.path.parent == shared / "output" / "activation"
        assert prepared.path.name == f"{prepared.fingerprint[:16]}.h5"
        kept[speed] = prepared
    assert kept[0.6].path != kept[0.3].path
    for speed, prepared in kept.items():
        conf = inline_case(shared, source, speed=speed)
        recipe = config_recipe(conf)
        assert ensure_prepared(conf, recipe, geo, MPI.COMM_WORLD, prepare=False) == prepared
        times = read_prepared(prepared, geo, [ACTIVATION_TIME])[ACTIVATION_TIME]
        x = times.function_space.tabulate_dof_coordinates()[:, 0]
        assert_same(times.x.array, np.maximum(x - 0.25, 0) / speed, atol=1e-10)


def test_what_needs_preparing():
    solved = recipe_of(box([0, 0], [1, 1]))
    field = recipe_of({"type": "field", "field": "lat"})
    mixed = recipe_of(box([0, 0], [1, 1]), durrer())
    assert needs_preparing(square_conf(), solved)
    assert not needs_preparing(square_conf(), field)
    assert not needs_preparing(square_conf(method="stimulus"), solved)
    assert not needs_preparing(square_conf(method="stimulus"), field)
    assert needs_preparing(square_conf(method="stimulus"), mixed)
    assert not needs_preparing(square_conf(method="prescribed", times="lat"), None)


def test_prepared_times_are_read_back(shared):
    conf = prepared_case(shared)
    geo = build_geometry(conf.geometry, MPI.COMM_WORLD)
    prepared = prepare(conf, geo=geo)
    assert prepared.path == shared / f"activation-{prepared.fingerprint[:16]}.h5"
    read = read_prepared(prepared, geo, [ACTIVATION_TIME])[ACTIVATION_TIME]
    recipe = load_recipe(conf.activation.file)
    assert_same(
        read.x.array,
        eikonal_times(recipe, conf, geo, "mm").x.array,
    )
    assert [p.name for p in shared.iterdir() if p.suffix == ".h5"] == [prepared.path.name]


def test_a_durrer_stimulus_prepares_its_cell_times(biv, shared):
    conf, geo = biv
    sources = (box([-9, -9, -9], [9, 9, 9]), durrer(time="3 ms"))
    geometry = conf.geometry.model_dump(mode="json")
    conf = prepared_case(shared, *sources, method="stimulus", geometry=geometry)
    prepared = prepare(conf, geo=geo)
    name = endocardial_name(1)
    assert name == "endocardial_time_1"
    read = read_prepared(prepared, geo, [name])[name]
    library = EndocardialActivation.from_geometry(geo, mesh_unit="cm", anterior_point=ANTERIOR)
    assert_same(read.x.array, library.cell_activation_times.x.array + 3)
    assert MPI.COMM_WORLD.allreduce(int(np.isinf(read.x.array).sum())) > 0
    with pytest.raises(ConfigError, match=r"activation-\w+\.h5.*beat activation"):
        read_prepared(prepared, geo, [ACTIVATION_TIME])


@pytest.mark.parametrize("change", ["velocity", "geometry", "method"])
def test_run_rebuilds_a_stale_file(biv, shared, change):
    from test_cli_geometry import file_conf
    from test_cli_geometry import write_recipe as write_slab

    comm = MPI.COMM_WORLD
    geometry, sources = None, (box([0.0, 0.0], [0.25, 1.0]),)
    if change == "geometry":
        if comm.rank == 0:
            write_slab(shared)
        comm.barrier()
        geometry = file_conf(shared).model_dump(mode="json")
        geometry["fibers"] = {"type": "isotropic"}
        sources = ({"type": "marker", "marker": "X0"},)
    if change == "method":
        geometry, sources = biv[0].geometry.model_dump(mode="json"), (durrer(),)
    conf = prepared_case(shared, *sources, geometry=geometry)
    path = prepare(conf).path
    stamp = path.stat().st_mtime_ns
    comm.barrier()
    write(conf.activation.file, "# a comment\n" + conf.activation.file.read_text())
    prepare(conf, prepare=False)
    assert path.stat().st_mtime_ns == stamp
    comm.barrier()

    if change == "velocity":
        conf = prepared_case(shared, *sources, velocity=0.3)
    elif change == "geometry":
        if comm.rank == 0:
            write_slab(shared, dx=0.00025)
        comm.barrier()
    else:
        conf = prepared_case(shared, *sources, geometry=geometry, method="stimulus")
    geo = build_geometry(conf.geometry, comm)
    with pytest.raises(ConfigError, match=r"activation-\w+\.h5.*beat activation"):
        prepare(conf, geo=geo, prepare=False)
    assert path.stat().st_mtime_ns == stamp
    comm.barrier()
    prepared = prepare(conf, geo=geo)
    # into a file of its own: the old one stays, for the configs that still need it
    assert prepared.path != path and path.stat().st_mtime_ns == stamp
    name = endocardial_name(0) if change == "method" else ACTIVATION_TIME
    times = read_prepared(prepared, geo, [name])[name]
    if change == "velocity":
        x = times.function_space.tabulate_dof_coordinates()[:, 0]
        assert_same(times.x.array, np.maximum(x - 0.25, 0) / 0.3, atol=1e-10)
    comm.barrier()
    prepare(conf, geo=geo, prepare=False)


def _recorded_times(path):
    with h5py.File(path, "r") as f:
        return json.loads(f.attrs[activation.PREPARED_ATTRIBUTE])["times"]


@pytest.mark.parametrize("method", ["eikonal", "stimulus"])
def test_a_file_replaced_after_the_check_is_refused(biv, shared, method):
    """Two runs that need the same times, started together: the second prepares them again, with
    other values (as a random_endocardial source does on another number of ranks), between the
    first's check and its read. A config with other fibres keeps its times in a file of its own."""
    comm = MPI.COMM_WORLD
    later = {"time": "3 ms"} if method == "stimulus" else {}  # its times do not read the fibres
    if method == "eikonal":
        geometry = square_conf().geometry.model_dump(mode="json")
        source, unit = box([0.0, 0.0], [0.25, 0.25]), "mm"
    else:
        geometry, source, unit = biv[0].geometry.model_dump(mode="json"), durrer(), "cm"
    path = shared / "activation.toml"
    velocity = {"fibre": 0.6, "sheet": 0.1}
    write(path, {"source": [source], "eikonal": {"velocity": velocity}})
    first, second = (
        eikonal_conf(
            {**geometry, "fibers": {"type": "axis", "direction": direction}},
            file=str(path),
            method=method,
        )
        for direction in ("x", "y")
    )
    recipe, geo = load_recipe(path), build_geometry(first.geometry, comm)
    prepared = prepare(first, geo=geo)

    def read():
        if method == "eikonal":
            return activation.activation_times(first, recipe, geo, comm, prepared)
        time = dolfinx.fem.Constant(geo.mesh, 0.0)
        return build_stimuli(first, recipe, geo, time, unit, 1.0, comm=comm, prepared=prepared)

    read()
    write(path, {"source": [{**source, **later}], "eikonal": {"velocity": velocity}})
    assert prepare(second).path != prepared.path
    write(path, {"source": [source], "eikonal": {"velocity": velocity}})
    read()  # its file was left alone
    comm.barrier()
    if comm.rank == 0:
        with h5py.File(prepared.path, "r+") as f:
            record = json.loads(f.attrs[activation.PREPARED_ATTRIBUTE])
            f.attrs[activation.PREPARED_ATTRIBUTE] = json.dumps({**record, "times": "others"})
    comm.barrier()
    with pytest.raises(ConfigError, match=r"activation-\w+\.h5 was replaced.*start this run again"):
        read()
    comm.barrier()
    prepare(first, geo=geo)  # the same fingerprint: up to date, and not computed again
    assert _recorded_times(prepared.path) == "others"


@pytest.mark.parametrize("kind", ["memory", "file"])
def test_file_does_not_depend_on_ranks(biv, shared, kind):
    comm = MPI.COMM_WORLD
    geometry, sources, method = None, (box([0.0, 0.0], [0.25, 0.25]),), "eikonal"
    names = [ACTIVATION_TIME]
    if kind == "file":  # with inf, on cells
        geometry, sources = biv[0].geometry.model_dump(mode="json"), (durrer(),)
        method, names = "stimulus", [endocardial_name(0)]
    conf = prepared_case(shared, *sources, geometry=geometry, method=method)
    recipe = load_recipe(conf.activation.file)
    everywhere = build_geometry(conf.geometry, comm)
    alone = build_geometry(conf.geometry, MPI.COMM_SELF)

    def read(geo):
        return in_input_order(read_prepared(prepared, geo, names)[names[0]])

    # written on one rank, read on all
    if comm.rank == 0:
        ensure_prepared(conf, recipe, alone, MPI.COMM_SELF, prepare=True)
    comm.barrier()
    # the same fingerprint
    prepared = ensure_prepared(conf, recipe, everywhere, comm, prepare=False)
    serial = read(alone)
    assert_same(read(everywhere), serial, rtol=1e-12)
    assert np.isinf(serial).any() == (kind == "file")
    # and back
    comm.barrier()
    if comm.rank == 0:
        prepared.path.unlink()
    comm.barrier()
    prepared = ensure_prepared(conf, recipe, everywhere, comm, prepare=True)
    ensure_prepared(conf, recipe, alone, MPI.COMM_SELF, prepare=False)
    assert_same(read(alone), serial, atol=1e-5)  # another solve
    assert_same(read(alone), read(everywhere))


def test_loading_a_folder_keeps_the_fingerprint(shared):
    comm = MPI.COMM_WORLD
    generated = {
        "type": "lv_ellipsoid",
        "psize_ref": 5.0,
        "unit": "mm",
        "folder": str(shared / "mesh"),
    }
    from beat.cli.geometry import cache_folder

    conf = prepared_case(shared, geometry=generated)
    recipe = load_recipe(conf.activation.file)
    build_geometry(conf.geometry, comm)
    folder = {"type": "folder", "folder": str(cache_folder(conf.geometry)), "unit": "mm"}
    for geometry in (generated, folder):
        conf = prepared_case(shared, geometry=geometry)
        first = fingerprint(conf, recipe, "mm")
        build_geometry(conf.geometry, comm)
        assert fingerprint(conf, recipe, "mm") == first
        assert fingerprint(conf, recipe, "cm") != first
    assert comm.allgather(first) == [first] * comm.size
    # the folder may hold beat's own output, or the user's files
    write(Path(folder["folder"]) / "notes.txt", "mine")
    assert fingerprint(conf, recipe, "mm") == first


def test_the_fingerprint_follows_what_the_times_depend_on(shared):
    """And nothing else, or `--no-prepare` and restarts are refused for no reason."""
    write(shared / "lat.h5", "a")
    field = {"type": "field", "field": "lat"}
    conf = prepared_case(shared, field, durrer(), method="stimulus")
    data = conf.model_dump(mode="json")
    table = {"file": str(shared / "lat.h5"), "name": "t", "element": "P_1", "unit": "ms"}
    fibers = {"type": "axis", "direction": "x"}
    fields = {"fields": {"lat": table}}
    conf = Config.model_validate({**data, **fields})
    along_x = Config.model_validate(
        {**data, **fields, "geometry": {**data["geometry"], "fibers": fibers}},
    )
    recipe = load_recipe(conf.activation.file)
    first = fingerprint(conf, recipe, "mm")

    # a stimulus prepares the times of its durrer sources alone, on the endocardium
    conf.activation.start = ureg.Quantity(5, "ms")  # added at run time
    recipe.eikonal = None
    assert fingerprint(conf, recipe, "mm") == first
    MPI.COMM_WORLD.barrier()
    write(shared / "lat.h5", "b")
    assert fingerprint(conf, recipe, "mm") == first
    assert fingerprint(along_x, recipe, "mm") == first
    edited = recipe_of({**field, "time": "3 ms"}, durrer())
    assert fingerprint(conf, edited, "mm") == first
    assert fingerprint(conf, recipe_of(field, durrer(time="3 ms")), "mm") != first
    assert fingerprint(conf, recipe_of(durrer(), field), "mm") != first  # named by their places

    # the eikonal equation reads all of the recipe, and the fibres
    square = {"type": "rectangle", "lx": 1.0, "ly": 1.0, "dx": 0.25, "unit": "mm"}
    plain, along_x = square_conf(), eikonal_conf({**square, "fibers": fibers})
    recipe, moved = recipe_of(box([0, 0], [1, 1])), recipe_of(box([0, 0], [1, 0.5]))
    assert fingerprint(plain, recipe, "mm") != fingerprint(along_x, recipe, "mm")
    assert fingerprint(plain, recipe, "mm") != fingerprint(plain, moved, "mm")


@pytest.mark.parametrize("contents", ["hdf5", "text"])
@pytest.mark.parametrize("may_prepare", [True, False])
def test_foreign_h5_is_not_overwritten(shared, contents, may_prepare):
    """Review Focus 4: a file of the user's own, such as measured times."""
    path = prepare(prepared_case(shared)).path
    MPI.COMM_WORLD.barrier()
    if MPI.COMM_WORLD.rank == 0:
        path.unlink()
        if contents == "text":
            path.write_text("measured")
        else:
            with h5py.File(path, "w") as f:
                f["t"] = [1.0, 2.0]
    MPI.COMM_WORLD.barrier()
    before = path.read_bytes()
    MPI.COMM_WORLD.barrier()
    with pytest.raises(ConfigError, match=r"activation-\w+\.h5.*not.*beat.*rename"):
        prepare(prepared_case(shared), prepare=may_prepare)
    MPI.COMM_WORLD.barrier()
    assert path.read_bytes() == before
    assert [p.name for p in shared.glob("*.h5")] == [path.name]


def test_failed_write_leaves_the_old_file(shared, monkeypatch):
    conf = prepared_case(shared)
    path = prepare(conf).path
    before = path.read_bytes()

    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(activation.io4dolfinx, "write_function", fail)
    changed = prepared_case(shared, velocity=0.3)
    with pytest.raises(OSError, match="disk full"):
        prepare(changed)
    MPI.COMM_WORLD.barrier()
    assert path.read_bytes() == before
    assert sorted(p.name for p in shared.iterdir()) == [path.name, "activation.toml"]
    conf = prepared_case(shared)
    prepare(conf, prepare=False)  # still the file of the first recipe


def test_a_failed_replace_on_rank_0_raises_everywhere(shared, monkeypatch):
    path = prepare(prepared_case(shared)).path
    before = path.read_bytes()
    changed = prepared_case(shared, velocity=0.3)

    def fail(*args):
        raise OSError("disk full")

    if MPI.COMM_WORLD.rank == 0:
        monkeypatch.setattr(activation.os, "replace", fail)
    with pytest.raises(OSError, match="disk full"):
        prepare(changed)
    MPI.COMM_WORLD.barrier()
    assert path.read_bytes() == before
    assert sorted(p.name for p in shared.iterdir()) == [path.name, "activation.toml"]


def test_the_geometry_is_hashed_once(shared, monkeypatch):
    """Its file may be large."""
    calls = []
    hashed = activation._geometry_sha256
    monkeypatch.setattr(
        activation,
        "_geometry_sha256",
        lambda conf: calls.append(1) or hashed(conf),
    )
    conf = prepared_case(shared)
    prepare(conf)
    assert MPI.COMM_WORLD.allreduce(len(calls)) == 1
    prepare(conf, prepare=False)
    assert MPI.COMM_WORLD.allreduce(len(calls)) == 2


# --- the eikonal method -------------------------------------------------------------------

TEN_TUSSCHER = TEMPLATES_DIR / "pvc" / "tentusscher_panfilov_2006_epi_cell.ode"
TOR_ORD = TEMPLATES_DIR / "slab" / "ToRORd_dynCl_endo.ode"
#: Its own stimulus off
QUIET = {"stim_amplitude": 0.0}
#: An action potential of about 30 ms, after which the cell can fire again within 120 ms
SHORT = {**QUIET, "g_CaL": 0.0, "g_Kr": 1.5, "g_Ks": 4.0}
STRIP = {"type": "rectangle", "lx": 3.0, "ly": 0.5, "dx": 0.25, "unit": "mm"}
EDGE = {"type": "box", "min": [0.0, 0.0], "max": [0.25, 0.5]}
FIELD = {"type": "field", "field": "t_a"}
#: The strip's left half endo, its right half mid, and no node epi
LAYERS = {
    "source": "rule",
    "rule": "transmural",
    "endo_markers": ["X0"],
    "epi_marker": "X1",
    "endo_size": 0.5,
    "epi_size": 0.0,
}


def tissue(folder, *sources, pde="theta", parameters=QUIET, end="8 ms", solver=None, **activation):
    """A strip of ten Tusscher tissue, activated at 0.6 mm/ms by ``sources`` (its left edge)."""
    recipe = folder / "activation.toml"
    write(recipe, {"source": list(sources or (EDGE,)), "eikonal": SPEED})
    settings = {"file": str(recipe), "method": "eikonal", **activation}
    return Config.model_validate(
        {
            "geometry": STRIP,
            "cell": {"ode_file": str(TEN_TUSSCHER), "v_name": "V", "parameters": parameters},
            "activation": settings,
            "solver": {
                "dt": "0.05 ms",
                "end_time": end,
                "pde": {"type": pde},
                **(solver or {}),
            },
            "output": {"folder": str(folder / "output")},
        },
    )


def with_times_file(conf, folder, times, unit="ms"):
    """``conf`` with ``times``, a function of the coordinates, as its field ``t_a``."""
    geo = build_geometry(conf.geometry, MPI.COMM_WORLD)
    f = dolfinx.fem.Function(dolfinx.fem.functionspace(geo.mesh, ("Lagrange", 1)), name="t_a")
    f.interpolate(times)
    path = folder / "times.h5"
    if MPI.COMM_WORLD.rank == 0:
        path.unlink(missing_ok=True)
    MPI.COMM_WORLD.barrier()
    io4dolfinx.write_function(path, f, name="t_a", backend="h5py", on_input_mesh=True)
    MPI.COMM_WORLD.barrier()
    table = {"file": str(path), "name": "t_a", "element": "P_1", "unit": unit}
    return Config.model_validate({**conf.model_dump(mode="json"), "fields": {"t_a": table}})


def upstrokes(sim, level=-20.0):
    """When ``v`` rises through ``level`` at this rank's own nodes, one row per time (which must be
    as many at every node), and the nodes' coordinates. ``v`` is read after each step, without
    synchronizing it."""
    dt = ms(sim.conf.solver.dt)
    n = sim.v.function_space.dofmap.index_map.size_local
    rises: list[list[float]] = [[] for _ in range(n)]
    before = sim.v.x.array[:n].copy()
    for step in range(round(sim.conf.solver.t_end_ms() / dt)):
        sim.time.value = step * dt
        sim.solver.step((step * dt, (step + 1) * dt))
        v = sim.v.x.array[:n].copy()
        for node in np.flatnonzero((before < level) & (v >= level)):
            rises[node].append((step + 1) * dt)
        before = v
    counts = set().union(*MPI.COMM_WORLD.allgather({len(r) for r in rises}))
    assert len(counts) == 1, f"the nodes fired {sorted(counts)} times"
    x = sim.v.function_space.tabulate_dof_coordinates()[:n]
    return np.array(rises).T, x


def assert_between(values, low, high):
    """``low <= values <= high`` on every rank."""
    comm = MPI.COMM_WORLD
    first = comm.allreduce(float(np.min(values, initial=np.inf)), op=MPI.MIN)
    last = comm.allreduce(float(np.max(values, initial=-np.inf)), op=MPI.MAX)
    assert low <= first and last <= high, (first, last)


def from_the_edge(x):
    """The eikonal times of ``EDGE``."""
    return np.maximum(x[:, 0] - 0.25, 0) / 0.6


@pytest.mark.parametrize("pde", ["theta", "none"])
def test_eikonal_activates_each_node_at_its_time(shared, pde):
    sim = build_simulation(tissue(shared, pde=pde, start="3 ms", end="10 ms"))
    assert sim.stimuli.stimuli == []
    (fired,), x = upstrokes(sim)
    after = fired - (3.0 + from_the_edge(x))
    # with diffusion the neighbours may pull a node up a little before its own foot does
    assert_between(after, 0.0 if pde == "none" else -0.5, 2.0)


# with a PDE the interval is the period only once the tissue has recovered from the first beat
@pytest.mark.parametrize(("pde", "period"), [("none", 120), ("theta", 250)])
def test_eikonal_fires_again_after_one_period(shared, pde, period):
    end = f"{period + 7} ms"
    conf = tissue(shared, pde=pde, parameters=SHORT, end=end, period=f"{period} ms")
    (first, second), x = upstrokes(build_simulation(conf))
    assert_between(first - from_the_edge(x), 0.0 if pde == "none" else -0.5, 2.0)
    assert_between(second - first - period, -0.05 - 1e-9, 0.05 + 1e-9)


def test_foot_settings_reach_the_foot(shared):
    """A foot five times slower takes about five times as long to excite a cell."""
    foot = {"A": 0.91, "tau_F": "1.25 ms", "duration": "10 ms"}
    sim = build_simulation(tissue(shared, pde="none", foot=foot, end="12 ms"))
    (fired,), x = upstrokes(sim)
    assert_between(fired - from_the_edge(x), 3.0, 8.0)


def test_field_source_is_t_a_directly(shared, monkeypatch):
    def never(*args, **kwargs):
        raise AssertionError("the eikonal equation was solved")

    monkeypatch.setattr(activation, "EikonalSolver", never)
    conf = tissue(shared, {**FIELD, "time": "2 ms"}, pde="none", start="2 ms", end="10 ms")
    conf = with_times_file(conf, shared, lambda x: 0.001 * x[0] + 0.002 * x[1], unit="s")
    (fired,), x = upstrokes(build_simulation(conf, prepare=False))
    assert_between(fired - (4.0 + x[:, 0] + 2 * x[:, 1]), 0.0, 2.0)
    MPI.COMM_WORLD.barrier()
    assert prepared_files(shared) == []


@pytest.mark.parametrize("missing", [np.inf, np.nan])
def test_eikonal_refuses_unreached_nodes(shared, missing):
    """Review Focus 5: scar, or tissue never mapped."""
    conf = with_times_file(
        tissue(shared, FIELD),
        shared,
        lambda x: np.where(x[0] > 3.0 - 1e-9, missing, x[0]),  # the 3 vertices of an edge
    )
    with pytest.raises(ConfigError, match=r"source\.0 \(field\).*'t_a'.* 3 "):
        build_simulation(conf)


@pytest.mark.parametrize(
    ("source", "latency", "first"),
    [(EDGE, "-2 ms", "-1"), ({**EDGE, "time": "-2 ms"}, "0 ms", "-1"), (FIELD, "0 ms", "-0.5")],
    ids=["latency", "time", "field"],
)
def test_eikonal_refuses_times_before_the_run(shared, source, latency, first):
    """Such a node misses its first beat, which without a period is its only one."""

    def case(start):
        conf = tissue(shared, source, pde="none", start=start)
        write(
            shared / "activation.toml",
            {"source": [source], "eikonal": {**SPEED, "latency": latency}},
        )
        # the 3 vertices of the left edge
        return with_times_file(conf, shared, lambda x: np.where(x[0] < 1e-9, -1.5, x[0]))

    # -1 ms at x <= 0.25 and 0.42 ms later every 0.25 mm: before 0 up to x = 0.75, 4 times 3 nodes
    nodes = {"-1": 12, "-0.5": 3}[first]
    message = rf'"eikonal": {nodes} nodes would fire .* at {first} ms.*activation\.start'
    with pytest.raises(ConfigError, match=message):
        build_simulation(case("1 ms"))
    build_simulation(case("2 ms"))


def normalized(folder, **activation):
    """The strip of Mitchell-Schaeffer tissue, whose v goes from 0 to 1."""
    conf = tissue(folder, pde="none", end="12 ms", **activation)
    data = conf.model_dump(mode="json")
    ode = TEMPLATES_DIR / "irksome_model_gotranx" / "mitchell_schaeffer.ode"
    data["cell"] |= {"ode_file": str(ode), "v_name": "v", "parameters": {}}
    return Config.model_validate(data)


def test_eikonal_refuses_a_rest_above_the_foot(shared):
    """The foot acts only below V_th, so it would never fire them."""
    message = r"activation\.foot\.V_th.*v = 0 .*39 nodes.*activation\.foot\.A"
    with pytest.raises(ConfigError, match=message):
        build_simulation(normalized(shared))
    with pytest.raises(ConfigError, match=message):  # at V_th the foot is off too
        build_simulation(normalized(shared, foot={"V_th": 0.0, "A": 0.01}))
    sim = build_simulation(normalized(shared, foot={"V_th": 0.5, "A": 0.01}))
    (fired,), x = upstrokes(sim, level=0.6)
    assert_between(fired - from_the_edge(x), 0.0, 3.0)


def test_a_restart_of_excited_cells_is_not_refused(shared):
    """The foot's threshold concerns the initial states, not those of the checkpoint."""
    conf = tissue(shared, end="8 ms")
    folder = run(conf)
    conf.solver.end_time = ureg.Quantity(9, "ms")
    sim = build_simulation(conf, restart=True)
    _load_restart(sim)
    assert_between(sim.v.x.array, conf.activation.foot.V_th, np.inf)
    MPI.COMM_WORLD.barrier()
    assert run(conf, restart=True) == folder
    assert read_restart_meta(folder)["t"] == pytest.approx(9.0)


def test_merged_half_steps_keep_the_activation(shared):
    fired = []
    for merge in (True, False):
        solver = {"splitting": "strang", "merge_half_steps": merge}
        sim = build_simulation(tissue(shared, solver=solver))
        (times,), x = upstrokes(sim)
        assert sim.solver.synchronized != merge  # the steps really were merged
        order = np.lexsort(x.T)
        fired.append(times[order])
    assert_between(fired[0] - fired[1], -0.05 - 1e-9, 0.05 + 1e-9)


def test_durrer_stimulus_matches_the_library(biv, shared):
    """Over two beats, each cell's current is the library's of each beat's start."""
    data = minimal_config_dict(shared, solver={"end_time": "130 ms"})
    data["geometry"] = biv[0].geometry.model_dump(mode="json")
    MPI.COMM_WORLD.barrier()  # every rank has just written the default recipe
    write(shared / "activation.toml", {"source": [durrer(time="3 ms")]})
    data["activation"] |= {"amplitude": "30 uA/cm**2", "start": "2 ms", "period": "80 ms"}
    conf = Config.model_validate(data)
    sim = build_simulation(conf)
    geo, dt = sim.geo, 0.1
    library = EndocardialActivation.from_geometry(geo, mesh_unit="cm", anterior_point=ANTERIOR)
    expected = [
        library.stimulus(sim.time, dt, amplitude=30.0, duration=1.0, start=start)
        for start in (5.0, 85.0)
    ]
    w = ufl.TestFunction(dolfinx.fem.functionspace(geo.mesh, ("DG", 0)))
    ours, theirs = (
        dolfinx.fem.form(sum(s.expr * w * s.dz for s in stimuli))
        for stimuli in (sim.stimuli.stimuli, expected)
    )
    last = library.summary()["last_stimulus"]
    for t in (5.02, 5.0 + 0.5 * last, 5.0 + last, 85.5, 85.0 + 0.5 * last):
        sim.time.value = t
        current = dolfinx.fem.assemble_vector(theirs).array
        assert MPI.COMM_WORLD.allreduce(float(current.max(initial=0.0)), op=MPI.MAX) > 0
        assert_same(dolfinx.fem.assemble_vector(ours).array, current, rtol=1e-12)


# --- the cells' own stimulus --------------------------------------------------------------


def test_cell_stimulus_is_found_by_its_names():
    without_amplitude = ["g_Na", "stim_start", "stim_period", "stim_duration"]
    assert cell_stimulus(without_amplitude) is None
    names = ["stim_amplitude", "stim_start", "stim_period", "stim_duration", "g_Na"]
    assert cell_stimulus(names) == CellStimulus(
        start="stim_start",
        period="stim_period",
        duration="stim_duration",
        amplitude="stim_amplitude",
        wraps=True,
    )
    names = ["i_Stim_Start", "i_Stim_Period", "i_Stim_PulseDuration", "i_Stim_Amplitude"]
    assert cell_stimulus(names) == CellStimulus(*names, wraps=False)


@pytest.mark.parametrize("method", ["stimulus", "eikonal"])
@pytest.mark.parametrize("amplitude", [-52.0, 0.0])
def test_cells_own_stimulus_warns(shared, caplog, method, amplitude):
    """Review Focus 2: it would fire the whole tissue at once and hide the activation."""
    parameters = {"stim_amplitude": amplitude} if amplitude == 0.0 else {}
    conf = tissue(shared, method=method, amplitude="50000 uA/cm**3", parameters=parameters)
    with caplog.at_level(logging.WARNING):
        build_simulation(conf)
    assert ("cell.parameters.stim_amplitude" in caplog.text) == (amplitude != 0.0)


def test_cells_own_stimulus_warning_names_the_key_in_use(shared, caplog):
    """A region's own value is not turned off by `cell.parameters`."""
    data = tissue(shared, parameters={"stim_amplitude": -40.0}).model_dump(mode="json")
    data["cell"] |= {
        "layers": LAYERS,
        "regions": {
            "mid": {"parameters": {"stim_amplitude": -52.0}},
            "epi": {"parameters": {"stim_amplitude": 0.0}},
        },
    }
    with caplog.at_level(logging.WARNING):
        build_simulation(Config.model_validate(data))
    message = next(r.getMessage() for r in caplog.records if "own stimulus is on" in r.getMessage())
    assert "cell.regions.mid.parameters.stim_amplitude = 0" in message
    assert "cell.parameters.stim_amplitude = 0" in message  # endo's
    assert "regions.endo" not in message and "epi" not in message


def test_cells_own_stimulus_does_not_warn_without_an_activation(shared, caplog):
    data = tissue(shared, parameters={}).model_dump(mode="json")
    with caplog.at_level(logging.WARNING):
        build_simulation(Config.model_validate({**data, "activation": None}))
    assert "stim_amplitude" not in caplog.text


# --- the prescribed method ----------------------------------------------------------------

PERIOD = 20.0


def measured(x):
    """Activation times (ms) that tell every node of the strip apart, off the time steps."""
    return 1.013 + 1.7 * x[0] + 0.31 * x[1]


def prescribed(
    folder,
    times=measured,
    *,
    end="28 ms",
    cell=None,
    solver=None,
    unit="ms",
    **activation,
):
    """The strip without a PDE, its cells' own stimulus at ``times``."""
    conf = tissue(folder, pde="none", parameters={}, end=end, solver=solver)
    data = conf.model_dump(mode="json")
    data["activation"] = {"method": "prescribed", "times": "t_a", **activation}
    data["cell"] |= cell or {}
    return with_times_file(Config.model_validate(data), folder, times, unit)


def jumps(sim, rate=10.0, quiet=3.0):
    """The start of every step at which ``v`` begins to rise faster than ``rate`` (mV/ms), as the
    cells' own stimulus makes it do at once, after ``quiet`` ms without: one row per beat (as many
    at every node of this rank), and the nodes' coordinates."""
    dt = ms(sim.conf.solver.dt)
    n = sim.v.function_space.dofmap.index_map.size_local
    found: list[list[float]] = [[] for _ in range(n)]
    last = np.full(n, -np.inf)
    before = sim.v.x.array[:n].copy()
    for step in range(round(sim.conf.solver.t_end_ms() / dt)):
        t = step * dt
        sim.time.value = t
        sim.solver.step((t, t + dt))
        v = sim.v.x.array[:n].copy()
        rising = (v - before) / dt > rate
        for node in np.flatnonzero(rising & (t - last > quiet)):
            found[node].append(t)
        last[rising] = t
        before = v
    counts = set().union(*MPI.COMM_WORLD.allgather({len(f) for f in found}))
    assert len(counts) == 1, f"the nodes jumped {sorted(counts)} times"
    x = sim.v.function_space.tabulate_dof_coordinates()[:n]
    return np.array(found).T, x


@pytest.mark.parametrize("backend", ["numpy", "c"])
@pytest.mark.parametrize("model", [(TOR_ORD, "v"), (TEN_TUSSCHER, "V")], ids=["tor_ord", "tt"])
def test_prescribed_fires_each_node_at_its_time_and_again(shared, model, backend, caplog):
    ode_file, v_name = model
    conf = prescribed(
        shared,
        cell={"ode_file": str(ode_file), "v_name": v_name},
        solver={"ode": {"type": "dolfin", "backend": backend}},
        start="1 ms",
        period=f"{PERIOD} ms",
    )
    with caplog.at_level(logging.WARNING):
        sim = build_simulation(conf)
    assert "own stimulus is on" not in caplog.text  # it is the activation
    (first, second), x = jumps(sim)
    times = 1.0 + measured(x.T)
    assert_between(first - times, -0.05, 0.05)
    assert_between(second - times - PERIOD, -0.05, 0.05)


@pytest.mark.parametrize("backend", ["numpy", "c"])
def test_prescribed_beside_regions(shared, backend):
    cell = {
        "layers": LAYERS,
        "steady_state": {"num_beats": 1, "BCL": "30 ms"},
        "regions": {
            "mid": {"parameters": {"g_CaL": 0.0}},
            "epi": {"parameters": {"stim_amplitude": 0.0}},  # no node is epi
        },
    }
    solver = {"ode": {"type": "dolfin", "backend": backend}}
    conf = prescribed(shared, cell=cell, solver=solver, period=f"{PERIOD} ms")
    sim = build_simulation(conf)
    paced = build_cell_model(conf.cell, shared / "without").init_states
    ids = sim.cell.region_ids
    assert not np.allclose(paced[ids["mid"]], paced[ids["endo"]])
    n = sim.ode.markers.function_space.dofmap.index_map.size_local
    counts = {
        name: MPI.COMM_WORLD.allreduce(int(np.sum(sim.ode.markers.x.array[:n] == i)))
        for name, i in ids.items()
    }
    assert counts["mid"] > 0 and counts["endo"] > 0 and counts["epi"] == 0
    for i in ids.values():
        states = sim.ode.values(i)
        assert_same(states, np.repeat(paced[i][:, None], states.shape[1], axis=1))
        assert sim.ode.parameters[i].shape == (sim.ode.num_parameters(i), sim.ode.num_points(i))
    # each region keeps its own other values
    g_CaL = sim.cell.module["parameter"]["g_CaL"]
    default = sim.cell.module["init_parameter_values"]()[g_CaL]
    assert default > 0
    assert_same(sim.ode.parameters[ids["mid"]][g_CaL], 0.0)
    assert_same(sim.ode.parameters[ids["endo"]][g_CaL], default)
    (first, second), x = jumps(sim)
    assert_between(first - measured(x.T), -0.05, 0.05)
    assert_between(second - measured(x.T) - PERIOD, -0.05, 0.05)


def test_prescribed_without_period_fires_once(shared):
    """Not again after the cell model's own period either. The recipe is not read."""
    cell = {"parameters": {"stim_period": PERIOD}}
    conf = prescribed(shared, cell=cell, file=str(shared / "no-such.toml"))
    sim = build_simulation(conf)
    (only,), x = jumps(sim)
    assert_between(only - measured(x.T), -0.05, 0.05)
    assert not (shared / "no-such.h5").exists()


def test_prescribed_unit_is_applied(shared):
    conf = prescribed(shared, lambda x: 1e-3 * measured(x), end="8 ms", unit="s")
    (only,), x = jumps(build_simulation(conf))
    assert_between(only - measured(x.T), -0.05, 0.05)


#: A model whose stimulus has names of its own
OTHER_NAMES = """
parameters(k = 0.1, on_at = 0.0, every = 1e9, amplitude = 20.0)
states(v = 0.0)
phase = time - on_at - floor((time - on_at) / every) * every
dv_dt = Conditional(And(Ge(time, on_at), Le(phase, 1.0)), amplitude, 0) - k * v
"""


def other_names(folder):
    ode = folder / "other.ode"
    if MPI.COMM_WORLD.rank == 0:
        ode.write_text(OTHER_NAMES)
    MPI.COMM_WORLD.barrier()
    return {"ode_file": str(ode), "v_name": "v"}


def test_prescribed_takes_the_names_of_another_model(shared):
    conf = prescribed(
        shared,
        cell=other_names(shared),
        start_parameter="on_at",
        period_parameter="every",
        period=f"{PERIOD} ms",
    )
    (first, second), x = jumps(build_simulation(conf))
    assert_between(first - measured(x.T), -0.05, 0.05)
    assert_between(second - measured(x.T) - PERIOD, -0.05, 0.05)


def test_given_names_win_over_the_detected_ones(shared):
    conf = prescribed(shared, start_parameter="stim_duration", period_parameter="g_Na")
    cell = build_cell_model(conf.cell, shared / "cache")
    geo = build_geometry(conf.geometry, MPI.COMM_WORLD)
    assert set(prescribed_parameters(conf, geo, cell, MPI.COMM_WORLD)) == {"stim_duration", "g_Na"}


def test_a_start_parameter_of_its_own_does_not_take_the_known_period(shared, caplog):
    """Review: with another stimulus's start, the period of the one beat knows by name
    (stim_period) is not that stimulus's period, and is left alone."""
    cell = build_cell_model(prescribed(shared).cell, shared / "cache")
    geo = build_geometry(prescribed(shared).geometry, MPI.COMM_WORLD)
    conf = prescribed(shared, start_parameter="stim_duration", period="20 ms")
    with pytest.raises(
        ConfigError,
        match=r"period_parameter is required.*stim_duration.*stim_start",
    ):
        prescribed_parameters(conf, geo, cell, MPI.COMM_WORLD)
    conf = prescribed(shared, start_parameter="stim_duration")
    with caplog.at_level(logging.WARNING):
        assert set(prescribed_parameters(conf, geo, cell, MPI.COMM_WORLD)) == {"stim_duration"}
    assert "activation.period_parameter" in caplog.text


@pytest.mark.parametrize(
    ("amplitude", "message"),
    [
        ({"parameters": {"stim_amplitude": 0.0}}, r"cell\.parameters\.stim_amplitude"),
        (
            {
                "layers": LAYERS,
                "regions": {"mid": {"parameters": {"stim_amplitude": 0.0}}},
            },
            r"mid.*cell\.regions\.mid\.parameters\.stim_amplitude",
        ),
    ],
)
def test_prescribed_refuses_a_stimulus_that_is_off(shared, amplitude, message):
    """Review Focus 3: every config with a PDE stimulus turns the cells' own off."""
    with pytest.raises(ConfigError, match=message):
        build_simulation(prescribed(shared, cell=amplitude))


def test_prescribed_accepts_an_amplitude_a_region_turns_on(shared):
    regions = {name: {"parameters": {"stim_amplitude": -52.0}} for name in ("mid", "endo")}
    cell = {"parameters": QUIET, "layers": LAYERS, "regions": regions}
    build_simulation(prescribed(shared, cell=cell))


@pytest.mark.parametrize("missing", [np.inf, np.nan])
def test_prescribed_refuses_nodes_without_a_time(shared, missing):
    """Review Focus 5: scar, or tissue never mapped."""
    conf = prescribed(shared, lambda x: np.where(x[0] > 3.0 - 1e-9, missing, x[0]))
    with pytest.raises(ConfigError, match=r"activation\.times.*'t_a'.* 3 nodes.*prescribed"):
        build_simulation(conf)


def test_prescribed_refuses_a_model_without_the_parameters(shared):
    cell = other_names(shared)
    with pytest.raises(ConfigError, match=r"activation\.start_parameter"):
        build_simulation(prescribed(shared, cell=cell))
    conf = prescribed(shared, cell=cell, start_parameter="on_at", period="20 ms")
    with pytest.raises(ConfigError, match=r"activation\.period_parameter"):
        build_simulation(conf)
    for key in ("start_parameter", "period_parameter"):
        names = {"start_parameter": "on_at", key: "nonsense"}
        with pytest.raises(ConfigError, match=rf"activation\.{key}.*nonsense"):
            build_simulation(prescribed(shared, cell=cell, **names))


@pytest.mark.parametrize("ode", ["irksome", "external_operator"])
def test_prescribed_refuses_the_other_cell_steps(shared, ode):
    with pytest.raises(ValueError, match=rf"solver\.ode.*{ode}.*prescribed"):
        prescribed(shared, solver={"ode": {"type": ode}})


def test_prescribed_refuses_nodes_that_would_never_fire(shared):
    """Ten Tusscher's stimulus starts at ``start`` of each period from t = 0; ToR-ORd's counts
    its periods from ``start``."""

    def late(x):  # the 3 vertices of the right edge a whole period after t = 0, with the start
        return np.where(x[0] > 3.0 - 1e-9, 18.0, x[0])

    beats = {"start": "2 ms", "period": f"{PERIOD} ms"}
    with pytest.raises(ConfigError, match=r" 3 nodes.*activation\.period"):
        build_simulation(prescribed(shared, late, **beats))
    build_simulation(prescribed(shared, late, start="2 ms"))
    tor_ord = {"ode_file": str(TOR_ORD), "v_name": "v"}
    (first, second), x = jumps(
        build_simulation(prescribed(shared, late, cell=tor_ord, end="41 ms", **beats)),
    )
    assert_between(first - 2.0 - late(x.T), -0.05, 0.05)
    assert_between(second - first, PERIOD - 0.05 - 1e-9, PERIOD + 0.05 + 1e-9)


@pytest.mark.parametrize(
    "cell",
    [{}, {"ode_file": str(TOR_ORD), "v_name": "v"}],
    ids=["tt", "tor_ord"],
)
def test_prescribed_refuses_times_before_the_run(shared, cell):
    """Such a node misses its first beat, which without a period is its only one."""

    def early(x):  # the 3 vertices of the left edge
        return np.where(x[0] < 1e-9, -1.5, x[0])

    with pytest.raises(ConfigError, match=r" 3 nodes.*-0\.5 ms.*activation\.start"):
        build_simulation(prescribed(shared, early, cell=cell, start="1 ms"))
    build_simulation(prescribed(shared, early, cell=cell, start="1.5 ms"))


def test_prescribed_refuses_a_pulse_the_period_cuts(shared):
    """Ten Tusscher's stimulus ends with the period: one cut to 0.4 of its 1 ms fires nothing."""

    def until(last):  # the 3 vertices of the right edge at ``last``
        return lambda x: np.where(x[0] > 3.0 - 1e-9, last, x[0])

    beats = {"start": "2 ms", "period": f"{PERIOD} ms"}
    build_simulation(prescribed(shared, until(17.0), **beats))  # the whole pulse, to 20 ms
    with pytest.raises(ConfigError, match=r" 3 nodes.*cut.*19 ms.*activation\.period"):
        build_simulation(prescribed(shared, until(17.05), **beats))
    # the pulse is as long as the node's own region has it: the right edge is mid
    longer = {"parameters": {"stim_duration": 3.0}}
    for region, refused in (("endo", False), ("mid", True)):
        cell = {"layers": LAYERS, "regions": {region: longer}}
        conf = prescribed(shared, until(16.0), cell=cell, **beats)
        if refused:
            with pytest.raises(ConfigError, match=r" 3 nodes.*cut.*17 ms"):
                build_simulation(conf)
        else:
            build_simulation(conf)


def test_a_start_parameter_alone_warns_of_the_models_own_period(shared, caplog):
    def warned(**names):
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            build_simulation(prescribed(shared, cell=other_names(shared), **names))
        return "activation.period_parameter" in caplog.text

    assert warned(start_parameter="on_at")
    assert not warned(start_parameter="on_at", period_parameter="every")


@pytest.mark.parametrize("model", [(TOR_ORD, "v"), (TEN_TUSSCHER, "V")], ids=["tor_ord", "tt"])
def test_prescribed_refuses_a_period_no_longer_than_the_pulse(shared, model):
    """The cells' own stimulus would never go off."""
    ode_file, v_name = model
    cell = {"ode_file": str(ode_file), "v_name": v_name}
    for period in ("0.5 ms", "1 ms"):  # both models' pulses last 1 ms
        with pytest.raises(ConfigError, match=r"activation\.period.*longer than.*= 1 ms"):
            build_simulation(prescribed(shared, lambda x: 0 * x[0], period=period, cell=cell))
    # in the regions the tissue has: the right half is mid
    duration = "i_Stim_PulseDuration" if ode_file == TOR_ORD else "stim_duration"
    cell |= {"layers": LAYERS, "regions": {"mid": {"parameters": {duration: 9.0}}}}
    with pytest.raises(ConfigError, match=r"activation\.period.*longer than.*= 9 ms"):
        build_simulation(prescribed(shared, lambda x: 0 * x[0], period="5 ms", cell=cell))
