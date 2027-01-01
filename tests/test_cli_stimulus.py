"""PDE stimuli from the sources of ``activation.toml``."""

import logging

from mpi4py import MPI

import dolfinx
import numpy as np
import pytest
import ufl
from cli_helpers import minimal_config_dict

from beat.cli.config import Config, ConfigError, ms
from beat.cli.geometry import build_geometry
from beat.cli.sources import Recipe
from beat.cli.stimulus import build_stimuli

BOX = {"type": "box", "min": [0.0, 0.0], "max": [0.5, 0.5]}
POINT = {"type": "point", "point": [0.1, 0.1]}
MARKER = {"type": "marker", "marker": "X0"}
CELLS = {"type": "marker", "marker": "SCAR"}
RANDOM = {
    "type": "random_endocardial",
    "markers": ["X0"],
    "num_points": 3,
    "seed": 1,
    "tol": 0.2,
    "delay_range": ["0 ms", "1 ms"],
}
FIELD = {"type": "field", "field": "t_a"}
DURRER = {"type": "durrer", "anterior": {"region": "PULMONARY_VALVE"}}

VOLUME = "1 uA/cm**3"
SURFACE = "1 uA/cm**2"


def times_field(geo, times, unit="ms"):
    """Give ``geo`` the P1 field ``t_a``, a function of the coordinates."""
    f = dolfinx.fem.Function(dolfinx.fem.functionspace(geo.mesh, ("Lagrange", 1)), name="t_a")
    f.interpolate(times)
    geo.additional_data["t_a"] = f
    geo.additional_data_info["t_a"] = {"unit": unit} if unit else {}


def setup(tmp_path, *sources, times=lambda x: 5 * x[0], end="20 ms", **activation):
    """The stimuli of ``sources`` on the unit square (mm), their time and the geometry, which has
    a cell marker ``SCAR`` (x >= 0.5) and the field ``t_a``."""
    settings = {"amplitude": None, "duration": "2 ms", **activation}
    data = minimal_config_dict(tmp_path, solver={"end_time": end})
    data["activation"].update(settings)
    conf = Config.model_validate(data)
    geo = build_geometry(conf.geometry, MPI.COMM_WORLD)
    scar = dolfinx.mesh.locate_entities(geo.mesh, 2, lambda x: x[0] >= 0.5 - 1e-12)
    geo.cfun = dolfinx.mesh.meshtags(geo.mesh, 2, scar, np.full(len(scar), 7, dtype=np.int32))
    geo.markers["SCAR"] = (7, 2)
    times_field(geo, times)
    time = dolfinx.fem.Constant(geo.mesh, 0.0)
    recipe = Recipe.model_validate({"source": list(sources)})
    stimuli = build_stimuli(
        conf,
        recipe,
        geo,
        time,
        "mm",
        conf.solver.t_end_ms(),
        comm=MPI.COMM_WORLD,
    )
    return stimuli, time, geo


class Current:
    """The current of a StimulusSet at a time, all its stimuli in one form, as in the PDE."""

    def __init__(self, stimuli, time, geo):
        self.stimuli, self.time, self.mesh = stimuli, time, geo.mesh
        one = dolfinx.fem.Constant(geo.mesh, 1.0)
        self.form = dolfinx.fem.form(sum(one * s.expr * s.dz for s in stimuli.stimuli))
        W = dolfinx.fem.functionspace(geo.mesh, ("DG", 0))
        w = ufl.TestFunction(W)
        self.cell_form = dolfinx.fem.form(sum(s.expr * w * s.dz for s in stimuli.stimuli))
        self.volumes = dolfinx.fem.assemble_vector(
            dolfinx.fem.form(w * ufl.dx(domain=geo.mesh)),
        ).array

    def _at(self, t):
        self.time.value = t
        for update in self.stimuli.updates:
            update()

    def total(self, t) -> float:
        self._at(t)
        return self.mesh.comm.allreduce(dolfinx.fem.assemble_scalar(self.form), op=MPI.SUM)

    def per_cell(self, t) -> np.ndarray:
        """The current density in each of this rank's own cells."""
        self._at(t)
        n = self.mesh.topology.index_map(2).size_local
        return dolfinx.fem.assemble_vector(self.cell_form).array[:n] / self.volumes[:n]


def owned_midpoints(geo):
    n = geo.mesh.topology.index_map(2).size_local
    return dolfinx.mesh.compute_midpoints(geo.mesh, 2, np.arange(n, dtype=np.int32))


# --- when -------------------------------------------------------------------------------


def test_source_time_and_start_add(tmp_path):
    source = {**BOX, "time": "1 ms"}
    current = Current(
        *setup(tmp_path, source, amplitude=VOLUME, start="2 ms", period="10 ms"),
    )
    for t in (3.0, 4.0, 5.0, 13.0, 15.0):
        assert current.total(t) > 0.0, t
    for t in (0.0, 2.9, 5.1, 12.9, 15.1):
        assert current.total(t) == 0.0, t


def test_each_source_has_its_own_time(tmp_path):
    """S1-S2 pacing: two sources on the same cells, in one form."""
    current = Current(*setup(tmp_path, BOX, {**BOX, "time": "5 ms"}, amplitude=VOLUME))
    one = current.total(1.0)
    assert one > 0.0
    assert current.total(3.0) == 0.0
    assert current.total(6.0) == one
    overlapping = Current(*setup(tmp_path, BOX, {**BOX, "time": "1 ms"}, amplitude=VOLUME))
    assert overlapping.total(1.5) == pytest.approx(2 * one, rel=1e-14)


# --- where ------------------------------------------------------------------------------


def test_sources_of_every_kind_add_up_in_one_form(tmp_path):
    sources = [BOX, POINT, CELLS, RANDOM, {**FIELD, "time": "-2 ms"}]
    amplitude = "1400 uA/cm**3"
    beat = {"amplitude": amplitude, "start": "2 ms"}
    alone = [Current(*setup(tmp_path, s, **beat)).total(3.5) for s in sources]
    assert all(a > 0.0 for a in alone)
    together = Current(*setup(tmp_path, *sources, **beat)).total(3.5)
    assert together == pytest.approx(sum(alone), rel=1e-12)


def test_facet_marker_is_a_current_through_the_surface(tmp_path):
    current = Current(*setup(tmp_path, MARKER, amplitude="1400 uA/cm**2", start="1 ms"))
    # amplitude / chi (1400 / cm), over the side of 1 mm: 1 uA / cm along 1 mm
    assert current.total(1.5) == pytest.approx(0.1, rel=1e-12)
    assert current.total(0.5) == current.total(3.5) == 0.0


def test_box_and_cell_marker_stimulate_their_cells(tmp_path):
    for source, inside in (
        (BOX, lambda x: (x[:, 0] < 0.5) & (x[:, 1] < 0.5)),
        (CELLS, lambda x: x[:, 0] > 0.5),
    ):
        stimuli, time, geo = setup(tmp_path, source, amplitude="1400 uA/cm**3")
        density = Current(stimuli, time, geo).per_cell(1.0)
        # amplitude / chi is 1 uA / cm**2 of membrane, 0.01 uA / mm**2
        expected = np.where(inside(owned_midpoints(geo)), 0.01, 0.0)
        np.testing.assert_allclose(density, expected, atol=1e-16, rtol=1e-12)


def test_random_endocardial_fires_after_its_delays(tmp_path):
    current = Current(*setup(tmp_path, RANDOM, amplitude=VOLUME, start="1 ms"))
    assert current.total(0.9) == 0.0
    assert current.total(2.5) > 0.0  # every delay is at most 1 ms, the pulse 2 ms
    assert current.total(4.1) == 0.0


# --- the membrane sources ---------------------------------------------------------------


def test_field_source_stimulates_each_cell_at_its_time(tmp_path):
    amplitude, duration, dt = 0.4, 2.0, 0.1  # 40 uA/cm**2 in uA/mm**2; ms; the config's dt
    stimuli, time, geo = setup(tmp_path, {**FIELD, "time": "1 ms"}, start="1 ms", end="10 ms")
    current = Current(stimuli, time, geo)
    t_mid = (np.arange(100) + 0.5) * dt  # where theta = 0.5 evaluates the stimulus
    density = np.array([current.per_cell(t) for t in t_mid])
    charge = density.sum(axis=0) * dt
    np.testing.assert_allclose(charge, amplitude * duration, rtol=1e-12)
    expected = 2.0 + 5 * owned_midpoints(geo)[:, 0]
    first = t_mid[np.argmax(density > 0, axis=0)]
    assert np.all(np.abs(first - expected) <= dt)


def test_field_source_repeats_every_beat(tmp_path):
    current = Current(*setup(tmp_path, FIELD, period="10 ms"))
    for t in (0.5, 2.0, 4.0):
        one = current.total(t)
        assert one > 0.0
        assert current.total(t + 10.0) == pytest.approx(one, rel=1e-12)
    assert current.total(9.0) == 0.0


def test_field_source_skips_non_finite_nodes(tmp_path, caplog):
    """Review Focus 5: scar, or tissue never mapped."""
    for missing in (np.inf, np.nan):
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="beat.cli.stimulus"):
            stimuli, time, geo = setup(
                tmp_path,
                FIELD,
                times=lambda x: np.where(x[0] > 0.5 + 1e-12, missing, 0.0),
            )
        density = Current(stimuli, time, geo).per_cell(1.0)
        reached = owned_midpoints(geo)[:, 0] < 0.5
        np.testing.assert_allclose(density, np.where(reached, 0.4, 0.0), rtol=1e-12)
        assert "source.0 (field)" in caplog.text
        assert "16 of the 32 cells" in caplog.text


# --- the amplitude ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("sources", "amplitude", "message"),
    [
        ([MARKER], VOLUME, r"source\.0 \(marker\).*uA/cm\*\*2"),
        ([BOX], SURFACE, r"source\.0 \(box\).*uA/cm\*\*3"),
        ([CELLS], SURFACE, r"source\.0 \(marker\).*uA/cm\*\*3"),
        ([FIELD, MARKER], SURFACE, r"source\.1 \(marker\).*source\.0 \(field\)"),
        ([MARKER, DURRER], SURFACE, r"source\.0 \(marker\).*source\.1 \(durrer\)"),
        ([MARKER, BOX], VOLUME, r"source\.0 \(marker\).*source\.1 \(box\)"),
        ([CELLS, MARKER], VOLUME, r"source\.1 \(marker\).*source\.0 \(marker\)"),
    ],
)
def test_amplitude_kinds_refused(tmp_path, sources, amplitude, message):
    with pytest.raises(ConfigError, match=message):
        setup(tmp_path, *sources, amplitude=amplitude)


@pytest.mark.parametrize(
    ("amplitude", "expected"),
    [
        (None, 0.4),  # 40 uA/cm**2, in uA/mm**2
        ("50 uA/cm**2", 0.5),
        ("1400 uA/cm**3", 0.01),  # divided by chi = 1400 / cm
    ],
)
def test_amplitude_kinds_of_a_field_source(tmp_path, amplitude, expected):
    current = Current(*setup(tmp_path, FIELD, times=lambda x: 0 * x[0], amplitude=amplitude))
    np.testing.assert_allclose(current.per_cell(1.0), expected, rtol=1e-12)


# --- what is refused, or not there -------------------------------------------------------


@pytest.mark.parametrize(
    ("source", "message"),
    [
        ({**MARKER, "marker": "ENDO"}, r"source\.0 \(marker\).*'ENDO'.*X0"),
        ({**BOX, "min": [0.0], "max": [1.0]}, r"source\.0 \(box\).*2 coordinates"),
        ({**BOX, "min": [5.0, 5.0], "max": [6.0, 6.0]}, r"source\.0 \(box\).*no cell"),
        ({**RANDOM, "num_points": 99}, r"source\.0 \(random_endocardial\).*num_points"),
    ],
)
def test_the_error_names_the_source(tmp_path, source, message):
    amplitude = SURFACE if source["type"] == "marker" else VOLUME
    with pytest.raises(ConfigError, match=message):
        setup(tmp_path, source, amplitude=amplitude)


@pytest.mark.parametrize(
    ("source", "message"),
    [
        (BOX, r"source\.0 \(box\): it would fire .*t = 0, at -2 ms"),
        (POINT, r"source\.0 \(point\): it would"),
        (CELLS, r"source\.0 \(marker\): it would"),
        (MARKER, r"source\.0 \(marker\): it would"),
        (RANDOM, r"source\.0 \(random_endocardial\): 3 points would fire"),
        # 5 x - 2 at the midpoints: before 0 in the cells with x < 0.4, 12 of the 32
        (FIELD, r"source\.0 \(field\): 12 cells would fire .*the first at -1\.58333 ms"),
    ],
    ids=["box", "point", "cells", "facets", "random", "field"],
)
def test_times_before_the_run_are_refused(tmp_path, source, message):
    """The current there would be missed, and without a period that is all there is."""
    amplitude = {"X0": SURFACE}.get(source.get("marker"), VOLUME)
    settings = {"amplitude": amplitude, "period": "10 ms"}
    source = {**source, "time": "-3 ms"}
    with pytest.raises(ConfigError, match=message + r".*activation\.start"):
        setup(tmp_path, source, start="1 ms", **settings)
    setup(tmp_path, source, start="3 ms", **settings)


def test_random_points_and_fields_are_judged_by_their_own_times(tmp_path):
    """Not by the source's ``time`` alone, which a delay or the field's value may make up for."""
    late = {**RANDOM, "delay_range": ["11 ms", "12 ms"], "time": "-10 ms"}
    setup(tmp_path, late, amplitude=VOLUME)
    setup(tmp_path, {**FIELD, "time": "-10 ms"}, times=lambda x: 20 + x[0])
    early = {**RANDOM, "delay_range": ["-2 ms", "-1 ms"]}
    with pytest.raises(ConfigError, match=r"\(random_endocardial\): 3 points would fire"):
        setup(tmp_path, early, amplitude=VOLUME)
    setup(tmp_path, early, amplitude=VOLUME, start="2 ms")


@pytest.mark.parametrize(("name", "dim"), [("SCAR", 2), ("NOWHERE", 1)])
def test_a_marker_that_tags_nothing_is_refused(tmp_path, name, dim):
    conf = Config.model_validate(minimal_config_dict(tmp_path))
    geo = build_geometry(conf.geometry, MPI.COMM_WORLD)
    none = np.zeros(0, dtype=np.int32)
    geo.cfun = dolfinx.mesh.meshtags(geo.mesh, 2, none, none)
    geo.markers[name] = (99, dim)
    recipe = Recipe.model_validate({"source": [{**MARKER, "marker": name}]})
    time = dolfinx.fem.Constant(geo.mesh, 0.0)
    with pytest.raises(ConfigError, match=rf"source\.0 \(marker\).*'{name}'.*no "):
        build_stimuli(conf, recipe, geo, time, "mm", 1.0, comm=MPI.COMM_WORLD)


def test_no_activation_is_no_stimulus(tmp_path, caplog):
    conf = Config.model_validate(minimal_config_dict(tmp_path, activation=None))
    geo = build_geometry(conf.geometry, MPI.COMM_WORLD)
    time = dolfinx.fem.Constant(geo.mesh, 0.0)
    with caplog.at_level(logging.WARNING, logger="beat.cli.stimulus"):
        stimuli = build_stimuli(conf, None, geo, time, "mm", 1.0, comm=MPI.COMM_WORLD)
    assert stimuli.stimuli == [] and stimuli.updates == []
    assert "[activation]" in caplog.text


def test_the_config_dt_is_the_pulse_window(tmp_path):
    """The pulse of a membrane source is averaged over the step it falls in."""
    stimuli, time, geo = setup(tmp_path, FIELD, times=lambda x: 0 * x[0] + 1.0)
    dt = ms(Config.model_validate(minimal_config_dict(tmp_path)).solver.dt)
    current = Current(stimuli, time, geo)
    np.testing.assert_allclose(current.per_cell(1.0), 0.2, rtol=1e-12)  # half on
    np.testing.assert_allclose(current.per_cell(1.0 + 0.25 * dt), 0.3, rtol=1e-10)
