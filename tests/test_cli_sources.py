"""``activation.toml`` (the recipe) and ``[activation]``: reading, refusals and the physics hash."""

from pathlib import Path

import pytest
import toml
from cli_helpers import minimal_config_dict
from pydantic import ValidationError

from beat.cli import TEMPLATES_DIR
from beat.cli.config import (
    ActivationConfig,
    BoxSource,
    Config,
    ConfigError,
    DurrerSource,
    FieldSource,
    MarkerSource,
    PointSource,
    RandomEndocardialSource,
    ms,
)
from beat.cli.overrides import dump_config, load_config, physics_hash
from beat.cli.sources import check_recipe, config_recipe, load_recipe

BOX = {"type": "box", "min": [0.0, 0.0], "max": [0.3, 0.3]}
POINT = {"type": "point", "point": [0.0, 0.0]}
MARKER = {"type": "marker", "marker": "X0"}
RANDOM = {"type": "random_endocardial"}
DURRER = {"type": "durrer", "anterior": {"region": "PULMONARY_VALVE"}}
FIELD = {"type": "field", "field": "t_a"}
EIKONAL = {"velocity": {"fibre": "0.6 mm/ms", "sheet": "0.4 mm/ms"}, "latency": "1 ms"}


def write_recipe(path: Path, *sources, **tables) -> Path:
    path.write_text(toml.dumps({"source": list(sources), **tables}))
    return path


def activation(tmp_path, **settings) -> Config:
    """The minimal config with ``settings`` in place of its whole [activation] table."""
    return Config.model_validate({**minimal_config_dict(tmp_path), "activation": settings})


# --- the recipe -------------------------------------------------------------------------


def test_recipe_reads_each_source_type(tmp_path):
    path = write_recipe(
        tmp_path / "a.toml",
        {**BOX, "time": "3 ms"},
        POINT,
        MARKER,
        RANDOM,
        DURRER,
        FIELD,
        eikonal={"velocity": {"fibre": "0.6 m/s"}},
    )
    recipe = load_recipe(path)
    box, point, marker, random, durrer, field = recipe.source
    assert isinstance(box, BoxSource) and box.max == [0.3, 0.3]
    assert ms(box.time) == 3.0
    assert all(ms(s.time) == 0.0 for s in recipe.source[1:])
    assert isinstance(point, PointSource) and point.radius.to("mm").magnitude == 0.0
    assert isinstance(marker, MarkerSource) and marker.marker == "X0"
    assert isinstance(random, RandomEndocardialSource) and random.markers is None
    assert (random.num_points, random.seed, random.tol) == (200, 0, 1.0)
    assert [ms(d) for d in random.delay_range] == [0.0, 4.0]
    assert isinstance(durrer, DurrerSource) and durrer.anterior.region == "PULMONARY_VALVE"
    assert durrer.velocity.to("mm/ms").magnitude == 2.0
    assert (durrer.max_height, durrer.cells) == (0.85, "myocardium")
    assert isinstance(field, FieldSource) and field.field == "t_a"
    assert recipe.eikonal is not None
    assert recipe.eikonal.velocity.fibre.to("mm/ms").magnitude == pytest.approx(0.6)
    assert recipe.eikonal.velocity.sheet is None and recipe.eikonal.velocity.normal is None
    assert ms(recipe.eikonal.latency) == 0.0


def test_durrer_anterior_as_a_point(tmp_path):
    source = {**DURRER, "anterior": {"point": [1.0, 2.0, 3.0]}}
    (durrer,) = load_recipe(write_recipe(tmp_path / "a.toml", source)).source
    assert durrer.anterior.point == [1.0, 2.0, 3.0]


SIX_TYPES = "'box', 'point', 'marker', 'random_endocardial', 'durrer', 'field'"


@pytest.mark.parametrize(
    ("sources", "message"),
    [
        ([{**DURRER, "min": [0.0]}], r"source\.0\.durrer\.min: Extra inputs"),
        ([{"type": "sphere"}], SIX_TYPES),
        ([], r"source: .*at least 1"),
        ([{**BOX, "max": [0.3, 0.0]}], "min < max"),
        ([{**BOX, "max": [0.3]}], "same length"),
        ([{"type": "durrer"}], r"source\.0\.durrer\.anterior: Field required"),
        ([{**DURRER, "anterior": {"region": "PV", "point": [0.0] * 3}}], "Extra inputs"),
        ([{**DURRER, "anterior": {"point": [0.0, 0.0]}}], "at least 3 items"),
        ([{**DURRER, "velocity": "0 mm/ms"}], r"velocity: .*positive"),
        ([{**POINT, "radius": "-1 mm"}], r"source\.0\.point\.radius: .*negative"),
        ([{**POINT, "radius": 1.0}], "units"),
        ([{**RANDOM, "markers": []}], "at least 1 item"),
        ([{**BOX, "min": [], "max": []}], "at least 1 item"),
        ([{**BOX, "max": [0.3, float("inf")]}], r"source\.0\.box\.max\.1: .*finite"),
        ([{**POINT, "point": []}], "at least 1 item"),
        ([{**POINT, "point": [float("nan"), 0.0]}], r"source\.0\.point\.point\.0: .*finite"),
        ([{**DURRER, "anterior": {"point": [0.0, 0.0, float("inf")]}}], "finite"),
        ([{**RANDOM, "delay_range": ["4 ms", "1 ms"]}], r"delay_range: .*smallest delay"),
        # Per-source pulse settings went to [activation]
        ([BOX, {**MARKER, "amplitude": "1 uA/cm**3"}], r"source\.1\.marker\.amplitude"),
    ],
)
def test_recipe_refuses(tmp_path, sources, message):
    path = write_recipe(tmp_path / "recipe.toml", *sources)
    with pytest.raises(ConfigError, match=message) as error:
        load_recipe(path)
    assert str(path) in str(error.value)


def test_recipe_refuses_a_bad_velocity_and_a_bad_file(tmp_path):
    path = write_recipe(tmp_path / "a.toml", BOX, eikonal={"velocity": {"fibre": "-1 mm/ms"}})
    with pytest.raises(ConfigError, match=r"eikonal\.velocity\.fibre: .*positive"):
        load_recipe(path)
    path.write_text("[[source]\n")
    with pytest.raises(ConfigError, match=r"a\.toml: invalid TOML"):
        load_recipe(path)
    with pytest.raises(ConfigError, match=r"nope\.toml does not exist"):
        load_recipe(tmp_path / "nope.toml")


# --- [activation] -----------------------------------------------------------------------


def test_stimulus_table_is_refused(tmp_path):
    data = minimal_config_dict(tmp_path)
    path = tmp_path / "config.toml"
    path.write_text(toml.dumps(data))
    with pytest.raises(ConfigError, match=r"\[activation\].*\[\[activation\.source\]\]"):
        load_config(path, sets=['stimulus.0.start="1 ms"'], environ={})
    path.write_text(toml.dumps({**data, "stimulus": [{"type": "marker", "marker": "X0"}]}))
    with pytest.raises(ConfigError, match=r"\[activation\].*\[\[activation\.source\]\]"):
        load_config(path, environ={})


def test_empty_stimulus_list_of_an_old_resolved_config_loads(tmp_path):
    """An older beat wrote `stimulus = []` into config.resolved.toml of a run without one."""
    data = minimal_config_dict(tmp_path, activation=None)
    old = Config.model_validate({**data, "stimulus": []})
    assert physics_hash(old) == physics_hash(Config.model_validate(data))


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"method": "stimulus"}, r"\[\[activation.source\]\].*activation.file"),
        ({"method": "eikonal"}, r"\[\[activation.source\]\].*activation.file"),
        ({"file": "a.toml", "method": "stimulus", "source": [BOX]}, "activation.file.*remove"),
        ({"file": "a.toml", "method": "eikonal", "eikonal": EIKONAL}, "activation.file.*remove"),
        ({"method": "stimulus", "source": [{"type": "blob"}]}, "blob"),
        ({"method": "stimulus", "source": [{**BOX, "amplitude": "1 uA/cm**3"}]}, "amplitude"),
        ({"method": "prescribed"}, "activation.times"),
        ({"file": "a.toml"}, "method"),
        ({"file": "a.toml", "method": "stimulus", "period": "2 ms"}, "activation.duration"),
        ({"file": "a.toml", "method": "eikonal", "period": "5 ms"}, "activation.foot.duration"),
        ({"times": "t_a", "method": "prescribed", "period": "0 ms"}, "positive"),
        ({"file": "a.toml", "method": "stimulus", "duration": "0 ms"}, "positive"),
        ({"file": "a.toml", "method": "eikonal", "foot": {"tau_F": "0 ms"}}, "positive"),
        ({"file": "a.toml", "method": "stimulus", "amplitude": "5 banana"}, "valid quantity"),
        ({"file": "a.toml", "method": "stimulus", "amplitude": "5 mV"}, "current density"),
        ({"file": "a.toml", "method": "stimulus", "amplitude": "5 uA/cm"}, "current density"),
    ],
)
def test_activation_refuses(tmp_path, settings, message):
    with pytest.raises(ValidationError, match=message):
        activation(tmp_path, **settings)


def test_period_is_compared_with_the_duration_the_method_uses(tmp_path):
    settings = {"file": "a.toml", "period": "4 ms"}
    activation(tmp_path, method="stimulus", **settings)  # the foot's 5 ms is not in use
    activation(tmp_path, method="eikonal", duration="4 ms", foot={"duration": "3 ms"}, **settings)
    activation(tmp_path, method="prescribed", times="t_a", duration="4 ms", **settings)


def test_no_pde_is_refused_with_a_stimulus_only(tmp_path):
    solver = {"pde": {"type": "none"}}
    data = minimal_config_dict(tmp_path, solver=solver)
    with pytest.raises(ValidationError, match=r'type = "none".*method = "stimulus"'):
        Config.model_validate(data)
    for settings in ({"activation": {"method": "eikonal"}}, {"activation": None}):
        conf = Config.model_validate(minimal_config_dict(tmp_path, solver=solver, **settings))
        assert conf.solver.pde.type == "none"


def test_keys_of_other_methods_are_allowed(tmp_path):
    conf = activation(tmp_path, file="a.toml", method="eikonal", amplitude="1 uA/cm**2")
    assert conf.activation is not None and conf.activation.method == "eikonal"
    foot = conf.activation.foot
    assert (foot.A, ms(foot.tau_F), foot.V_th, ms(foot.duration)) == (0.91, 0.25, -30.0, 5.0)


def test_activation_file_is_relative_to_the_config_and_is_not_read(tmp_path):
    path = tmp_path / "config.toml"
    data = minimal_config_dict(tmp_path, activation={"file": "sub/missing.toml"})
    path.write_text(toml.dumps(data))
    conf = load_config(path, environ={})
    assert conf.activation is not None
    assert conf.activation.file == tmp_path / "sub" / "missing.toml"


def test_starts_cover_every_beat():
    paced = ActivationConfig(file="a.toml", method="stimulus", start="10 ms", period="100 ms")
    assert paced.starts_ms(210) == [10, 110]
    assert paced.starts_ms(211) == [10, 110, 210]
    assert paced.starts_ms(5) == [10]
    once = ActivationConfig(file="a.toml", method="stimulus", start="10 ms")
    assert once.starts_ms(211) == [10]


# --- what needs both files --------------------------------------------------------------


def check(tmp_path, *sources, method="stimulus", eikonal=None, **settings):
    tables = {"eikonal": eikonal} if eikonal else {}
    path = write_recipe(tmp_path / "check.toml", *sources, **tables)
    conf = activation(tmp_path, file=str(path), method=method, **settings)
    check_recipe(conf, load_recipe(path))


@pytest.mark.parametrize(
    ("sources", "settings", "message"),
    [
        ([BOX], {"method": "eikonal"}, r"\[eikonal\]"),
        (
            [BOX, FIELD],
            {"method": "eikonal", "eikonal": EIKONAL},
            r"source\.1 \(field\).*source\.0 \(box\)",
        ),
        ([BOX], {}, r"amplitude.*source\.0 \(box\).*uA/cm\*\*3"),
        ([MARKER], {}, r"amplitude.*source\.0 \(marker\)"),
        ([BOX, DURRER], {}, r"source\.0 \(box\).*source\.1 \(durrer\)"),
        ([POINT], {"amplitude": "1 uA/cm**2"}, r"source\.0 \(point\).*uA/cm\*\*3"),
        ([DURRER, RANDOM], {"amplitude": "40 uA/cm**2"}, r"source\.1 \(random_endocardial\)"),
    ],
)
def test_check_recipe_refuses(tmp_path, sources, settings, message):
    with pytest.raises(ConfigError, match=message):
        check(tmp_path, *sources, **settings)


@pytest.mark.parametrize(
    ("sources", "settings"),
    [
        ([BOX, POINT, RANDOM, MARKER, DURRER, FIELD], {"amplitude": "1 uA/mm**3"}),
        ([MARKER], {"amplitude": "5000 uA/cm**2"}),
        ([DURRER, FIELD], {}),
        ([DURRER], {"amplitude": "40 uA/cm**2"}),
        ([BOX, DURRER], {"method": "eikonal", "eikonal": EIKONAL}),  # reads no amplitude
        ([FIELD], {"method": "eikonal"}),  # the times themselves: nothing to solve
        ([BOX], {"method": "prescribed", "times": "t_a"}),  # the recipe is not in use
    ],
)
def test_check_recipe_accepts(tmp_path, sources, settings):
    check(tmp_path, *sources, **settings)


# --- the physics hash -------------------------------------------------------------------


def test_hash_without_activation_is_unchanged(tmp_path):
    """Computed with beat 0.17.2 (e8513aa), whose default was `stimulus = []`."""
    conf = Config.model_validate(minimal_config_dict(tmp_path, activation=None))
    assert physics_hash(conf) == "8afec45d6fc6d243838100b2cb6d844da19ce1b561e85119f1e9fc07e4288a9c"
    pvc = load_config(TEMPLATES_DIR / "pvc" / "config.toml", environ={})
    assert physics_hash(pvc) == "9b3758ad5655ca132ebcd48b7d0ee4c7bdb75e24613aa5ee9ff89409337566e1"


def test_activation_physics(tmp_path):
    def hashed(source=BOX, eikonal=EIKONAL, comment="", name="activation.toml", **settings):
        path = write_recipe(tmp_path / name, source, eikonal=eikonal)
        path.write_text(comment + path.read_text())
        data = minimal_config_dict(tmp_path / "config", activation={"file": str(path), **settings})
        return physics_hash(Config.model_validate(data))

    moved_box = {**BOX, "max": [0.3, 0.4]}
    faster = {"velocity": {"fibre": "0.7 mm/ms", "sheet": "0.4 mm/ms"}}

    stimulus = hashed()
    assert hashed(comment="# a comment\n") == stimulus
    assert hashed(name="elsewhere.toml") == stimulus
    assert hashed(eikonal=faster) == stimulus
    assert hashed(foot={"A": 1.0}) == stimulus
    assert hashed(times="t_a", start_parameter="s") == stimulus
    assert hashed(source=moved_box) != stimulus
    assert hashed(source={**BOX, "time": "1 ms"}) != stimulus
    assert hashed(start="1 ms") != stimulus
    assert hashed(period="100 ms") != stimulus
    assert hashed(amplitude="1 uA/cm**3") != stimulus
    assert hashed(duration="1.5 ms") != stimulus

    eikonal = hashed(method="eikonal")
    assert eikonal != stimulus
    assert hashed(method="eikonal", amplitude="1 uA/cm**3", duration="3 ms") == eikonal
    assert hashed(method="eikonal", eikonal=faster) != eikonal
    assert hashed(method="eikonal", foot={"A": 1.0}) != eikonal
    assert hashed(method="eikonal", source=moved_box) != eikonal

    prescribed = hashed(method="prescribed", times="t_a")
    assert hashed(method="prescribed", times="t_a", source=moved_box) == prescribed
    assert hashed(method="prescribed", times="t_b") != prescribed
    assert hashed(method="prescribed", times="t_a", start_parameter="s") != prescribed


def test_a_field_source_has_no_eikonal_physics(tmp_path):
    """Under method = "eikonal" a `field` source gives the times: nothing reads [eikonal]."""
    faster = {"velocity": {"fibre": "0.7 mm/ms"}}

    def hashed(source, **tables):
        path = write_recipe(tmp_path / "activation.toml", source, **tables)
        settings = {"file": str(path), "method": "eikonal"}
        data = minimal_config_dict(tmp_path / "config", activation=settings)
        return physics_hash(Config.model_validate(data))

    assert hashed(FIELD, eikonal=faster) == hashed(FIELD, eikonal=EIKONAL) == hashed(FIELD)
    assert hashed(BOX, eikonal=faster) != hashed(BOX, eikonal=EIKONAL)


def inline(tmp_path, *sources, **settings):
    """The minimal config with its sources in it."""
    data = minimal_config_dict(tmp_path)
    del data["activation"]["file"]
    data["activation"] |= {"source": list(sources), **settings}
    return data


def test_sources_in_the_config_are_the_recipe_of_a_file(tmp_path):
    """The same sources, wherever they are written: the same recipe and the same physics."""
    sources = [{**BOX, "time": "3 ms"}, POINT, MARKER]
    for method in ("stimulus", "eikonal"):
        written = inline(tmp_path, *sources, method=method, eikonal=EIKONAL)
        conf = Config.model_validate(written)
        path = write_recipe(tmp_path / "shared.toml", *sources, eikonal=EIKONAL)
        data = minimal_config_dict(tmp_path, activation={"file": str(path), "method": method})
        shared = Config.model_validate(data)
        assert config_recipe(conf) == config_recipe(shared)
        assert physics_hash(conf) == physics_hash(shared)
        moved = Config.model_validate(inline(tmp_path, BOX, method=method, eikonal=EIKONAL))
        assert physics_hash(moved) != physics_hash(conf)


def test_sources_in_the_config_are_checked_against_it(tmp_path):
    conf = Config.model_validate(inline(tmp_path, BOX, method="eikonal"))
    with pytest.raises(ConfigError, match=r"\[activation\.eikonal\]"):
        config_recipe(conf)
    conf = Config.model_validate(inline(tmp_path, BOX, amplitude="1 uA/cm**2"))
    with pytest.raises(ConfigError, match=r"source\.0 \(box\).*uA/cm\*\*3"):
        config_recipe(conf)


def test_overrides_reach_the_sources_in_the_config(tmp_path):
    path = tmp_path / "config.toml"
    settings = {"method": "eikonal", "eikonal": EIKONAL}
    path.write_text(toml.dumps(inline(tmp_path, BOX, MARKER, **settings)))
    conf = load_config(
        path,
        environ={"BEAT_ACTIVATION__SOURCE__1__TIME": "4 ms"},
        sets=["activation.source.0.max=[0.5, 0.5]", 'activation.eikonal.latency="2 ms"'],
    )
    box, marker = conf.activation.source
    assert isinstance(box, BoxSource) and box.max == [0.5, 0.5]
    assert ms(marker.time) == 4
    assert ms(conf.activation.eikonal.latency) == 2
    with pytest.raises(ConfigError, match="out of range"):
        load_config(path, environ={}, sets=['activation.source.2.time="1 ms"'])


@pytest.mark.parametrize("source", [BOX, POINT, MARKER, RANDOM, DURRER, FIELD])
def test_every_source_survives_the_resolved_config(tmp_path, source):
    """config.resolved.toml holds the sources, so it describes the run by itself."""
    path = tmp_path / "config.toml"
    settings = {"method": "eikonal", "eikonal": EIKONAL}
    path.write_text(toml.dumps(inline(tmp_path, {**source, "time": "1.5 ms"}, **settings)))
    conf = load_config(path, environ={})
    dump_config(conf, tmp_path / "resolved.toml")
    again = load_config(tmp_path / "resolved.toml", environ={})
    assert again.model_dump(mode="json") == conf.model_dump(mode="json")
    assert physics_hash(again) == physics_hash(conf)


def test_physics_hash_of_a_loaded_recipe_does_not_read_the_file(tmp_path):
    conf = Config.model_validate(minimal_config_dict(tmp_path))
    before, recipe = physics_hash(conf), load_recipe(conf.activation.file)
    write_recipe(conf.activation.file, {**BOX, "max": [0.5, 0.5]})
    assert physics_hash(conf, recipe) == before != physics_hash(conf)


def test_activation_survives_the_resolved_config(tmp_path):
    path = tmp_path / "config.toml"
    settings = {"start": "10 ms", "period": "100 ms", "foot": {"tau_F": "0.3 ms"}}
    path.write_text(toml.dumps(minimal_config_dict(tmp_path, activation=settings)))
    conf = load_config(path, environ={})
    dump_config(conf, tmp_path / "resolved.toml")
    again = load_config(tmp_path / "resolved.toml", environ={})
    assert again.model_dump(mode="json") == conf.model_dump(mode="json")
    assert physics_hash(again) == physics_hash(conf)


def test_physics_hash_names_a_missing_recipe(tmp_path):
    data = minimal_config_dict(tmp_path, activation={"file": str(tmp_path / "nope.toml")})
    with pytest.raises(ConfigError, match=r"nope\.toml does not exist"):
        physics_hash(Config.model_validate(data))
