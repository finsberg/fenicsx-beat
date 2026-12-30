from pathlib import Path

import pytest
import toml
from cli_helpers import MITCHELL_SCHAEFFER_ODE, minimal_config_dict, without_activation

from beat.cli.config import Config, ConfigError, ms
from beat.cli.overrides import (
    apply_override,
    dump_config,
    env_overrides,
    file_hash,
    legacy_defaults_hint,
    load_config,
    parse_petsc_options,
    parse_value,
    physics_hash,
)


@pytest.fixture
def cfg_file(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text(toml.dumps(minimal_config_dict(tmp_path)))
    return path


def test_parse_value_toml_literals():
    assert parse_value("1") == 1
    assert parse_value("0.5") == 0.5
    assert parse_value("true") is True
    assert parse_value('"0.02 ms"') == "0.02 ms"
    assert parse_value("[1, 2]") == [1, 2]
    assert parse_value("0.02 ms") == "0.02 ms"  # bare string fallback


def test_apply_override_nested_and_list_index():
    data = {"output": {"fields": ["h", "m"]}, "rows": [{"start": "0 ms"}]}
    apply_override(data, "output.fields.1", "j")
    apply_override(data, "rows.0.start", "10 ms")
    apply_override(data, "solver.dt", "0.1 ms")
    assert data == {
        "output": {"fields": ["h", "j"]},
        "rows": [{"start": "10 ms"}],
        "solver": {"dt": "0.1 ms"},
    }


def test_apply_override_bad_index():
    with pytest.raises(ConfigError, match="index"):
        apply_override({"output": {"fields": []}}, "output.fields.3", "j")


def test_set_overrides_toml(cfg_file):
    conf = load_config(cfg_file, sets=['solver.dt="0.05 ms"'], environ={})
    assert ms(conf.solver.dt) == pytest.approx(0.05)


def test_set_without_equals_errors(cfg_file):
    with pytest.raises(ConfigError, match="KEY=VALUE"):
        load_config(cfg_file, sets=["solver.dt"], environ={})


def test_unknown_set_key_errors(cfg_file):
    with pytest.raises(ConfigError, match="solver.dtt"):
        load_config(cfg_file, sets=["solver.dtt=1"], environ={})


def test_env_keys_are_case_insensitive(cfg_file):
    env = {"BEAT_EP__C_M": "2 uF/cm**2", "BEAT_SOLVER__DT": "0.05 ms", "HOME": "/x"}
    assert dict(env_overrides(env)) == {"ep.C_m": "2 uF/cm**2", "solver.dt": "0.05 ms"}
    conf = load_config(cfg_file, environ=env)
    assert conf.ep.C_m.to("uF/cm**2").magnitude == pytest.approx(2.0)


def test_names_the_user_chose_keep_their_case():
    """`a` is a cell parameter (FitzHugh-Nagumo's), not `[activation.foot]`'s `A`."""
    data: dict = {}
    apply_override(data, "cell.parameters.a", 0.1)
    apply_override(data, "CELL.REGIONS.bcl.PARAMETERS.a", 0.2)
    apply_override(data, "activation.foot.a", 0.9)
    apply_override(data, "solver.bcl", "1 s")
    assert data == {
        "cell": {"parameters": {"a": 0.1}, "regions": {"bcl": {"parameters": {"a": 0.2}}}},
        "activation": {"foot": {"A": 0.9}},
        "solver": {"BCL": "1 s"},
    }
    assert env_overrides({"BEAT_CELL__PARAMETERS__a": "0.1"}) == [("cell.parameters.a", 0.1)]


def test_precedence_toml_env_set_flag(cfg_file, tmp_path):
    env = {"BEAT_SOLVER__DT": "0.05 ms", "BEAT_OUTPUT__FOLDER": "env_out"}
    conf = load_config(
        cfg_file,
        sets=['solver.dt="0.02 ms"', 'output.folder="set_out"'],
        environ=env,
        output_folder=Path("flag_out"),
    )
    assert ms(conf.solver.dt) == pytest.approx(0.02)  # --set beats env
    assert conf.output.folder == (Path.cwd() / "flag_out").resolve()  # flag beats --set


def test_relative_paths_resolve_against_config_dir(tmp_path, monkeypatch):
    sub = tmp_path / "case"
    sub.mkdir()
    data = minimal_config_dict(sub)
    data["cell"]["ode_file"] = "ms.ode"
    data["output"]["folder"] = "out"
    (sub / "config.toml").write_text(toml.dumps(data))
    monkeypatch.chdir(tmp_path)  # run from another directory
    conf = load_config(sub / "config.toml", environ={})
    assert conf.cell.ode_file == sub / "ms.ode"
    assert conf.output.folder == sub / "out"
    assert conf.geometry.folder == sub / "geometry"


def test_validation_error_becomes_config_error(cfg_file):
    with pytest.raises(ConfigError, match="solver"):
        load_config(cfg_file, sets=["solver.dt=1"], environ={})  # no unit


def test_missing_file(tmp_path):
    with pytest.raises(ConfigError, match="does not exist"):
        load_config(tmp_path / "nope.toml", environ={})


def test_petsc_options_flag(cfg_file):
    assert parse_petsc_options("-ksp_type cg -pc_type hypre -ksp_monitor") == {
        "ksp_type": "cg",
        "pc_type": "hypre",
        "ksp_monitor": True,
    }
    conf = load_config(cfg_file, environ={}, petsc_options="-ksp_type cg")
    assert conf.solver.petsc_options["ksp_type"] == "cg"


def test_dump_roundtrip(cfg_file, tmp_path):
    conf = load_config(cfg_file, environ={})
    out = tmp_path / "resolved.toml"
    dump_config(conf, out)
    again = load_config(out, environ={})
    assert again.model_dump(mode="json") == conf.model_dump(mode="json")


def test_dump_leaves_out_an_empty_fields_table(cfg_file, tmp_path):
    conf = load_config(cfg_file, environ={})
    assert conf.fields == {}
    out = tmp_path / "resolved.toml"
    dump_config(conf, out)
    assert "fields" not in toml.loads(out.read_text())


@pytest.mark.parametrize(
    "ecg",
    [
        {"electrodes": {"E": [2.0, 0.5]}},
        {"electrodes": {"E": [2.0, 0.5]}, "leads": "twelve-lead", "reference": "position"},
    ],
)
def test_dump_roundtrip_with_ecg(tmp_path, ecg):
    """config.resolved.toml holds the ECG section's defaults, reference = "potential" among
    them, also with leads = "none"; it loads back unchanged."""
    path = tmp_path / "config.toml"
    path.write_text(toml.dumps(minimal_config_dict(tmp_path, postprocess={"ecg": ecg})))
    conf = load_config(path, environ={})
    out = tmp_path / "resolved.toml"
    dump_config(conf, out)
    assert toml.loads(out.read_text())["postprocess"]["ecg"]["reference"] == (
        ecg.get("reference", "potential")
    )
    again = load_config(out, environ={})
    assert again.model_dump(mode="json") == conf.model_dump(mode="json")


def test_load_config_exclude_drops_tables_before_validation(tmp_path):
    """beat 0.7.x's config.resolved.toml has [postprocess] sigma_b, which beat now refuses."""
    path = tmp_path / "config.toml"
    path.write_text(toml.dumps(minimal_config_dict(tmp_path, postprocess={"sigma_b": 1.0})))
    with pytest.raises(ConfigError, match=r"postprocess\.ecg\.sigma_b"):
        load_config(path, environ={})
    conf = load_config(path, environ={}, exclude=("postprocess",))
    assert conf.postprocess == type(conf.postprocess)()


def test_dump_roundtrip_slab_template(tmp_path):
    """The shipped slab template has [postprocess.ecg] with leads = "none"."""
    from beat.cli import TEMPLATES_DIR

    conf = load_config(TEMPLATES_DIR / "slab" / "config.toml", environ={})
    assert conf.postprocess.ecg is not None and conf.postprocess.ecg.leads == "none"
    out = tmp_path / "resolved.toml"
    dump_config(conf, out)
    again = load_config(out, environ={})
    assert again.model_dump(mode="json") == conf.model_dump(mode="json")


def test_physics_hash_ignores_end_time_and_output(cfg_file):
    a = load_config(cfg_file, environ={})
    b = load_config(cfg_file, environ={}, sets=['solver.end_time="5 ms"', "output.log_every=3"])
    assert physics_hash(a) == physics_hash(b)


def test_physics_hash_changes_with_dt_and_ode_contents(cfg_file):
    a = load_config(cfg_file, environ={})
    b = load_config(cfg_file, environ={}, sets=['solver.dt="0.05 ms"'])
    hash_a = physics_hash(a)
    assert hash_a != physics_hash(b)
    a.cell.ode_file.write_text(a.cell.ode_file.read_text() + "\n# changed\n")
    assert physics_hash(load_config(cfg_file, environ={})) != hash_a


def _folder_geometry_cfg_file(tmp_path, folder_name="mesh_a"):
    ode = tmp_path / "ms.ode"
    ode.write_text(MITCHELL_SCHAEFFER_ODE)
    data = {
        "geometry": {"type": "folder", "unit": "mm", "folder": folder_name},
        "cell": {"ode_file": str(ode), "v_name": "v"},
        "solver": {"dt": "0.1 ms", "end_time": "0.3 ms"},
        "output": {"folder": str(tmp_path / "output"), "save_every": "0.1 ms"},
    }
    path = tmp_path / "config.toml"
    path.write_text(toml.dumps(data))
    return path


def test_physics_hash_folder_geometry_tracks_folder(tmp_path):
    cfg = _folder_geometry_cfg_file(tmp_path)
    a = load_config(cfg, environ={})
    b = load_config(cfg, environ={}, sets=['geometry.folder="mesh_b"'])
    assert physics_hash(a) != physics_hash(b)  # type="folder": folder IS the mesh


def test_physics_hash_ignores_folder_for_non_folder_geometry(cfg_file, tmp_path):
    # cfg_file's geometry.type is "rectangle": folder is just a mesh cache location.
    a = load_config(cfg_file, environ={})
    b = load_config(cfg_file, environ={}, sets=['geometry.folder="elsewhere"'])
    assert physics_hash(a) == physics_hash(b)

    data = minimal_config_dict(tmp_path, geometry={"type": "slab"})
    for key in ("lx", "ly", "dx"):
        data["geometry"].pop(key, None)
    slab_path = tmp_path / "slab.toml"
    slab_path.write_text(toml.dumps(data))
    c = load_config(slab_path, environ={})
    d = load_config(slab_path, environ={}, sets=['geometry.folder="elsewhere"'])
    assert physics_hash(c) == physics_hash(d)


def test_apply_override_through_scalar_errors():
    with pytest.raises(ConfigError, match="solver.dt.foo"):
        apply_override({"solver": {"dt": "0.1 ms"}}, "solver.dt.foo", "5")


def test_petsc_options_negative_number_value():
    assert parse_petsc_options("-ksp_rtol -1e-6 -pc_type hypre") == {
        "ksp_rtol": "-1e-6",
        "pc_type": "hypre",
    }
    assert parse_petsc_options("-ksp_max_it -3") == {"ksp_max_it": "-3"}


def test_file_hash_missing_file_errors(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        file_hash(tmp_path / "nope.txt")


def test_physics_hash_missing_ode_file_errors(cfg_file):
    conf = load_config(cfg_file, environ={})
    conf.cell.ode_file.unlink()
    with pytest.raises(ConfigError, match="not found"):
        physics_hash(conf)


def test_physics_hash_ignores_bcl(tmp_path):
    """solver.BCL only sets the run length (end = num_beats * BCL); it paces nothing, so it's
    excluded from the physics hash like end_time/num_beats."""
    by_time = tmp_path / "by_time.toml"
    by_time.write_text(toml.dumps(minimal_config_dict(tmp_path)))
    data = minimal_config_dict(tmp_path)
    data["solver"] = {"dt": "0.1 ms", "num_beats": 2, "BCL": "0.15 ms"}
    by_beats = tmp_path / "by_beats.toml"
    by_beats.write_text(toml.dumps(data))
    a = load_config(by_time, environ={})
    b = load_config(by_beats, environ={})
    c = load_config(by_beats, environ={}, sets=['solver.BCL="0.5 ms"'])
    assert physics_hash(a) == physics_hash(b) == physics_hash(c)


def test_env_vars_without_a_section_are_not_config_overrides(cfg_file):
    # BEAT_C_CACHE, BEAT_OPENMP, ... configure other parts of beat, not the config
    env = {"BEAT_C_CACHE": "/tmp/cache", "BEAT_OPENMP": "1", "BEAT_SOLVER__DT": "0.05 ms"}
    assert dict(env_overrides(env)) == {"solver.dt": "0.05 ms"}
    conf = load_config(cfg_file, environ=env)
    assert ms(conf.solver.dt) == pytest.approx(0.05)


def test_env_var_with_a_single_underscore_after_a_section_warns(cfg_file):
    with pytest.warns(UserWarning, match="BEAT_SOLVER__DT"):
        assert env_overrides({"BEAT_SOLVER_DT": "0.05 ms"}) == []


# physics_hash of cli_helpers.minimal_config_dict without a stimulus, computed with beat 0.17.2
# (e8513aa, `stimulus = []`), which hashed these configs as beat 0.12.0 did (before
# solver.splitting and cell.stiff_states existed). A checkpoint written by 0.12 must still
# restart after upgrading, so an equivalent config must hash to exactly these values (one with
# [[stimulus]] cannot: beat 0.18 refuses it). If a new
# config field makes this fail, drop the field from the hash while it has its default value.
OLD_SCHEME = {"scheme": "generalized_rush_larsen"}  # the beat <= 0.13 default
OLD_PDE = {"pde": {"linear_solver": "direct"}}  # the beat <= 0.16 default
LEGACY_PHYSICS_HASH = {
    1.0: "3c9fb71fd01f31372f93d6ffff9fa4643fded72fda246479106af634738c9a9c",
    0.5: "a88f21df6df5ca97e84806f71ba04ff17af94aec0dacf0fda7ac946097fbaad7",
}


@pytest.mark.parametrize(
    ("solver", "theta"),
    [
        ({"splitting": "godunov"}, 1.0),
        ({"splitting": "strang", "merge_half_steps": False}, 0.5),
        ({"theta": 1.0}, 1.0),
        ({"theta": 0.5}, 0.5),
    ],
)
def test_physics_hash_matches_beat_0_12(tmp_path, solver, theta):
    data = minimal_config_dict(
        tmp_path,
        activation=None,
        solver={**solver, **OLD_PDE},
        cell=OLD_SCHEME,
    )
    assert physics_hash(Config.model_validate(data)) == LEGACY_PHYSICS_HASH[theta]


def test_physics_hash_of_merged_strang_differs_from_legacy(tmp_path):
    data = minimal_config_dict(
        tmp_path,
        activation=None,
        solver={"splitting": "strang"},
        cell=OLD_SCHEME,
    )
    assert physics_hash(Config.model_validate(data)) != LEGACY_PHYSICS_HASH[0.5]


def test_physics_hash_with_default_stiff_states_matches_beat_0_12(tmp_path):
    data = minimal_config_dict(
        tmp_path,
        activation=None,
        solver={"splitting": "godunov", **OLD_PDE},
        cell={**OLD_SCHEME, "stiff_states": []},
    )
    assert physics_hash(Config.model_validate(data)) == LEGACY_PHYSICS_HASH[1.0]


def test_physics_hash_of_the_default_solver_differs_from_legacy(tmp_path):
    data = minimal_config_dict(
        tmp_path,
        activation=None,
        solver={"splitting": "godunov"},
        cell=OLD_SCHEME,
    )
    assert physics_hash(Config.model_validate(data)) != LEGACY_PHYSICS_HASH[1.0]


def test_set_solver_theta_override_maps_to_splitting(tmp_path):
    cfg = tmp_path / "config.toml"
    cfg.write_text(toml.dumps(minimal_config_dict(tmp_path)))
    conf = load_config(cfg, sets=["solver.theta=0.5"], environ={})
    assert conf.solver.splitting == "strang"


def test_env_solver_theta_override_maps_to_splitting(tmp_path):
    cfg = tmp_path / "config.toml"
    cfg.write_text(toml.dumps(minimal_config_dict(tmp_path)))
    conf = load_config(cfg, environ={"BEAT_SOLVER__THETA": "0.5"})
    assert conf.solver.splitting == "strang"


def _conf(tmp_path, cell=None, solver=None, **over):
    """A minimal config; ``cell.scheme`` is left to the default unless ``cell`` sets it."""
    data = minimal_config_dict(tmp_path, cell=cell or {}, solver=solver or {}, **over)
    if "scheme" not in (cell or {}):
        data["cell"].pop("scheme")
    return Config.model_validate(data)


_OLD = {"scheme": "generalized_rush_larsen"}, {"splitting": "godunov", **OLD_PDE}


def test_legacy_hint_names_both_keys_for_a_default_relying_config(tmp_path):
    old = _conf(tmp_path, cell=_OLD[0], solver=_OLD[1])
    hint = legacy_defaults_hint(_conf(tmp_path), physics_hash(old))
    assert "beat <= 0.13" in hint
    assert 'scheme = "generalized_rush_larsen" under [cell]' in hint
    assert 'splitting = "godunov" under [solver]' in hint


def test_legacy_hint_names_only_the_unset_key(tmp_path):
    old = _conf(tmp_path, cell=_OLD[0], solver=_OLD[1])
    new = _conf(tmp_path, solver={"splitting": "godunov"})
    hint = legacy_defaults_hint(new, physics_hash(old))
    assert 'scheme = "generalized_rush_larsen" under [cell]' in hint
    assert "splitting =" not in hint


def test_no_legacy_hint_for_a_real_physics_change(tmp_path):
    old = _conf(tmp_path, cell=_OLD[0], solver=_OLD[1])
    changed = _conf(tmp_path, solver={"dt": "0.025 ms"})
    assert legacy_defaults_hint(changed, physics_hash(old)) == ""


def test_no_legacy_hint_when_everything_is_explicit(tmp_path):
    old = _conf(tmp_path, cell=_OLD[0], solver=_OLD[1])
    new = _conf(tmp_path, cell={"scheme": "rush_larsen_2"}, solver={"splitting": "strang"})
    assert legacy_defaults_hint(new, physics_hash(old)) == ""


_OLD_STRANG = {"splitting": "strang", "merge_half_steps": False, **OLD_PDE}


def test_legacy_hint_names_the_linear_solver_for_a_0_16_run(tmp_path):
    old = _conf(tmp_path, solver=OLD_PDE)
    hint = legacy_defaults_hint(_conf(tmp_path), physics_hash(old))
    assert "beat <= 0.16" in hint
    assert 'linear_solver = "direct" under [solver.pde]' in hint
    assert '--set solver.pde.linear_solver="direct"' in hint
    assert "[cell]" not in hint
    assert "splitting =" not in hint


def test_legacy_hint_names_the_linear_solver_for_a_0_13_run(tmp_path):
    old = _conf(tmp_path, cell=_OLD[0], solver=_OLD[1])
    hint = legacy_defaults_hint(_conf(tmp_path), physics_hash(old))
    assert "beat <= 0.13" in hint
    assert 'linear_solver = "direct" under [solver.pde]' in hint


def test_legacy_hint_does_not_name_a_linear_solver_without_a_pde(tmp_path):
    no_pde = {"pde": {"type": "none"}}
    old = _conf(tmp_path, activation=None, cell=_OLD[0], solver={**_OLD[1], **no_pde})
    hint = legacy_defaults_hint(_conf(tmp_path, activation=None, solver=no_pde), physics_hash(old))
    assert 'splitting = "godunov" under [solver]' in hint
    assert "linear_solver" not in hint


def test_legacy_hint_names_only_merge_half_steps_for_explicit_strang(tmp_path):
    old = _conf(tmp_path, cell=_OLD[0], solver=_OLD_STRANG)
    new = _conf(tmp_path, cell=_OLD[0], solver={"splitting": "strang"})
    hint = legacy_defaults_hint(new, physics_hash(old))
    assert "merge_half_steps = false under [solver]" in hint
    assert "[cell]" not in hint
    assert "splitting =" not in hint


def test_legacy_hint_names_scheme_and_merge_half_steps_for_explicit_strang(tmp_path):
    old = _conf(tmp_path, cell=_OLD[0], solver=_OLD_STRANG)
    new = _conf(tmp_path, solver={"splitting": "strang"})
    hint = legacy_defaults_hint(new, physics_hash(old))
    assert 'scheme = "generalized_rush_larsen" under [cell]' in hint
    assert "merge_half_steps = false under [solver]" in hint
    assert "splitting =" not in hint


def test_legacy_hint_does_not_name_merge_half_steps_for_godunov(tmp_path):
    old = _conf(tmp_path, cell=_OLD[0], solver=_OLD[1])
    hint = legacy_defaults_hint(_conf(tmp_path), physics_hash(old))
    assert "merge_half_steps" not in hint


def test_legacy_hint_lines_parse_under_their_tables(tmp_path):
    old = _conf(tmp_path, cell=_OLD[0], solver=_OLD_STRANG)
    new = _conf(tmp_path, solver={"splitting": "strang"})
    hint = legacy_defaults_hint(new, physics_hash(old))
    data = minimal_config_dict(tmp_path, cell={}, solver={"splitting": "strang"})
    data["cell"].pop("scheme")
    # The suggested `key = value` lines, inserted under their [table] in TOML text.
    assert 'scheme = "generalized_rush_larsen" under [cell]' in hint
    assert "merge_half_steps = false under [solver]" in hint
    assert 'linear_solver = "direct" under [solver.pde]' in hint
    text = toml.dumps(data)
    text = text.replace("[cell]\n", '[cell]\nscheme = "generalized_rush_larsen"\n', 1)
    text = text.replace("[solver]\n", "[solver]\nmerge_half_steps = false\n", 1)
    text += '\n[solver.pde]\nlinear_solver = "direct"\n'
    path = tmp_path / "legacy.toml"
    path.write_text(text)
    conf = load_config(path, environ={})
    assert physics_hash(conf) == physics_hash(old)


def test_lump_mass_set_and_irksome_rejection(cfg_file):
    sets = ["solver.pde.type=theta", "solver.pde.lump_mass=true"]
    conf = load_config(cfg_file, sets=sets, environ={})
    assert conf.solver.pde.lump_mass is True
    with pytest.raises(ConfigError, match="lump_mass"):
        load_config(
            cfg_file,
            sets=["solver.pde.type=irksome", "solver.pde.lump_mass=true"],
            environ={},
        )


def test_physics_hash_changes_with_lump_mass(cfg_file):
    theta = ["solver.pde.type=theta"]
    a = load_config(cfg_file, environ={})
    b = load_config(cfg_file, environ={}, sets=[*theta, "solver.pde.lump_mass=false"])
    c = load_config(cfg_file, environ={}, sets=[*theta, "solver.pde.lump_mass=true"])
    assert physics_hash(a) == physics_hash(b)  # the default hashes as before the option existed
    assert physics_hash(a) != physics_hash(c)


@pytest.fixture
def shared(tmp_path):
    """Rank 0's ``tmp_path`` on every rank, for tests that write on rank 0 only."""
    from mpi4py import MPI

    return MPI.COMM_WORLD.bcast(tmp_path, root=0)


# --- [geometry] type = "file" -----------------------------------------------------------------


def _slab_recipe(folder, dx=0.0005):
    from mpi4py import MPI

    MPI.COMM_WORLD.barrier()
    if MPI.COMM_WORLD.rank == 0:
        (folder / "slab.toml").write_text(
            f'[generator]\ntype = "slab"\nlx = 0.002\nly = 0.001\nlz = 0.0005\n'
            f'dx = {dx}\nunit = "m"\n',
        )
    MPI.COMM_WORLD.barrier()


def _write_files(folder, **files):
    from mpi4py import MPI

    if MPI.COMM_WORLD.rank == 0:
        for name, content in files.items():
            (folder / name).write_bytes(content)
    MPI.COMM_WORLD.barrier()


def _file_conf(shared, **geometry):
    from mpi4py import MPI

    geometry = {"type": "file", "path": "slab.h5", **geometry}
    ode = shared / "ms.ode"
    data = {
        "geometry": geometry,
        "cell": {"ode_file": str(ode), "v_name": "v"},
        "solver": {"dt": "0.1 ms", "end_time": "0.3 ms"},
        "output": {"folder": str(shared / "output"), "save_every": "0.1 ms"},
    }
    path = shared / "config.toml"
    comm = MPI.COMM_WORLD
    if comm.rank == 0:  # shared shared: write on rank 0 only, then everyone reads
        ode.write_text(MITCHELL_SCHAEFFER_ODE)
        path.write_text(toml.dumps(data))
    comm.barrier()
    conf = load_config(path, environ={})
    comm.barrier()  # nobody rewrites the file before every rank has read it
    return conf


def test_file_geometry_paths_resolve_against_the_config(shared):
    from mpi4py import MPI

    if MPI.COMM_WORLD.rank == 0:
        (shared / "sub").mkdir()
    MPI.COMM_WORLD.barrier()
    conf = _file_conf(shared / "sub", path="../slab.h5", recipe="slab.toml")
    assert conf.geometry.path == (shared / "slab.h5").resolve()
    assert conf.geometry.recipe == (shared / "sub" / "slab.toml").resolve()
    assert _file_conf(shared / "sub", path="a.h5").geometry.recipe is None


def test_physics_hash_of_a_file_follows_its_recipe(shared):
    from mpi4py import MPI

    import cardiac_geometries as cg

    comm = MPI.COMM_WORLD
    _slab_recipe(shared)
    conf = _file_conf(shared, recipe="slab.toml")
    first = physics_hash(conf)
    cg.build(conf.geometry.recipe, conf.geometry.path, comm)
    assert physics_hash(conf) == first  # the hash is of the recipe, not of the built file
    assert physics_hash(_file_conf(shared, path="other.h5", recipe="slab.toml")) == first
    _slab_recipe(shared, dx=0.00025)
    assert physics_hash(_file_conf(shared, recipe="slab.toml")) != first


def test_physics_hash_of_a_file_without_recipe_follows_its_contents(shared):
    _write_files(shared, **{"a.h5": b"one", "b.h5": b"one", "c.h5": b"two"})
    a = physics_hash(_file_conf(shared, path="a.h5"))
    assert physics_hash(_file_conf(shared, path="b.h5")) == a  # same contents, another path
    assert physics_hash(_file_conf(shared, path="c.h5")) != a


def _geometry_file(folder, name, unit):
    """A geometry file ``name`` (a slab built from ``slab.toml``) recording ``unit``."""
    from mpi4py import MPI

    import cardiac_geometries as cg

    comm = MPI.COMM_WORLD
    _slab_recipe(folder)
    cg.build(folder / "slab.toml", folder / f"raw-{name}", comm)
    g = cg.geometry.Geometry.from_file(comm=comm, path=folder / f"raw-{name}")
    g.unit = unit
    g.save(folder / name)
    comm.barrier()


def test_the_unit_of_a_file_that_records_one_is_not_hashed(shared):
    """The file's unit is used, whatever geometry.unit says (with a warning)."""
    _geometry_file(shared, "a.h5", "m")
    plain = physics_hash(_file_conf(shared, path="a.h5"))
    assert physics_hash(_file_conf(shared, path="a.h5", unit="cm")) == plain
    assert physics_hash(_file_conf(shared, path="a.h5", unit="mm")) == plain


def test_the_unit_of_a_file_that_records_none_is_hashed(shared):
    """geometry.unit is then the mesh's unit: a restart or `beat post` with another one would
    read the mesh 10 times too large or small."""
    _geometry_file(shared, "a.h5", None)
    mm = physics_hash(_file_conf(shared, path="a.h5", unit="mm"))
    assert physics_hash(_file_conf(shared, path="a.h5", unit="mm")) == mm
    assert physics_hash(_file_conf(shared, path="a.h5", unit="cm")) != mm


def test_the_hash_of_a_file_with_a_recipe_never_waits_for_other_ranks(shared):
    """The hash is taken on rank 0 alone (output decision, post's run check): a collective
    resolve of the recipe would hang under two ranks. Not skip_in_parallel on purpose."""
    import json

    from mpi4py import MPI

    from beat.cli.postprocess import _check_matches_run
    from beat.cli.runner import decide_output

    comm = MPI.COMM_WORLD
    _slab_recipe(shared)
    conf = _file_conf(shared, recipe="slab.toml")
    if comm.rank == 0:
        conf.output.folder.mkdir(parents=True, exist_ok=True)
        meta = {"physics_hash": physics_hash(conf), "t": 0.0}
        (conf.output.folder / "restart.json").write_text(json.dumps(meta))
    comm.barrier()
    assert decide_output(conf, restart=True, overwrite=False, comm=comm) == "restart"
    _check_matches_run(conf, comm)


# Without an activation, computed with beat 0.17.2 (e8513aa, `stimulus = []`)
BASELINE_HASHES = {
    "slab": "ecf32c5c2c1163d2d2dbf0286a1b254de669582ec85b37a4e8293c751ec7ddb9",
    "niederer_benchmark": "ce387fe6da0eb6586a6a4df2cc0292eb5143333fd195d0e393ba4f858466ef33",
    "lv_endocardial": "be5960c9ae7e1b7741585daad036b3ae31f725edd9552d972e49c2ce0ba2a9bc",
    "ukb_atlas": "9c28ee217f4f955f50541281f2ce73f6c1e7131e1b06f349ad672c64041fc3ac",
    "pace_train": "b27863ba20a06eacb9ca4688a694d799b60c5306d804a3897c3b3faf06989205",
    "diffusion": "7ae7a09e233f2972b38643371b85eb7ce4add61ca064e975bc521001af3979fa",
}


@pytest.mark.parametrize("template", sorted(BASELINE_HASHES))
def test_physics_hashes_of_the_templates_are_those_of_beat_0_17_2(template, tmp_path):
    """A new config key must not move any existing run's hash (restarts)."""
    from mpi4py import MPI

    from beat.cli import main

    comm = MPI.COMM_WORLD
    tmp_path = comm.bcast(tmp_path, root=0)
    cfg = tmp_path / "config.toml"
    assert main(["init", str(cfg), "--template", template]) == 0
    if comm.rank == 0:
        without_activation(cfg)
    comm.barrier()
    assert physics_hash(load_config(cfg, environ={})) == BASELINE_HASHES[template]
