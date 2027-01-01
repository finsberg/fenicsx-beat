from mpi4py import MPI

import dolfinx
import pytest
import toml
from cli_helpers import minimal_config_dict

import beat
from beat.cli.calibration import numerics_differences
from beat.cli.cellmodel import build_cell_model, build_regions
from beat.cli.config import Config, ConfigError
from beat.cli.fields import Field
from beat.cli.geometry import build_conductivity, build_geometry
from beat.cli.overrides import load_config
from beat.cli.solvers import build_ode, build_pde, check_backends_available, ode_space
from beat.cli.sources import load_recipe
from beat.cli.stimulus import build_stimuli

try:
    # Irksome's own import-time check (irksome/ufl/deriv.py:check_irksome_import_order)
    # requires that irksome be imported before any UFL form is ever processed elsewhere in
    # the process (it registers a new UFL node type, which UFL's MultiFunction dispatch
    # cannot accommodate once it has already run once). In production this is guaranteed by
    # check_backends_available() running before build_pde()/build_ode(), but within this
    # single test file the theta-PDE tests (test_default_backends and friends) process UFL
    # forms first, so warm up irksome here at collection time -- before any test body runs --
    # the same way tests/test_irksome_odesolver.py does at its own module top.
    import irksome  # noqa: F401
except ImportError:
    pass


@pytest.fixture
def tmp_path(tmp_path):
    """Override pytest's built-in ``tmp_path`` so every rank shares rank 0's directory.

    See tests/test_cli_cellmodel.py for the full rationale: build_cell_model's on-disk codegen
    cache assumes a shared path across ranks, which pytest's per-process ``tmp_path`` is not
    under ``mpirun -n 2 pytest``.
    """
    return MPI.COMM_WORLD.bcast(tmp_path, root=0)


def stimuli_of(conf, geo, time):
    recipe = load_recipe(conf.activation.file)
    t_end = conf.solver.t_end_ms()
    return build_stimuli(conf, recipe, geo, time, "mm", t_end, comm=MPI.COMM_WORLD)


def assemble(tmp_path, solver=None, cell=None, field=None):
    """Build the PDE and ODE solver of the minimal config.

    ``field``, a function of the coordinates, becomes the categorical field ``f`` (legend
    ``low`` 0, ``high`` 1) that ``cell.layers`` may name.
    """
    data = minimal_config_dict(tmp_path)
    if solver:
        data["solver"].update(solver)
    if cell:
        data["cell"].update(cell)
    no_pde = data["solver"].get("pde", {}).get("type") == "none"
    if no_pde:
        data["activation"] = None  # a PDE stimulus needs a PDE
    conf = Config.model_validate(data)
    check_backends_available(conf.solver)
    geo = build_geometry(conf.geometry, MPI.COMM_WORLD)
    time = dolfinx.fem.Constant(geo.mesh, 0.0)
    pde = None
    if not no_pde:
        M = build_conductivity(conf.ep, geo, conf.geometry.fibers)
        stim = stimuli_of(conf, geo, time)
        pde = build_pde(conf.solver, geo.mesh, time, M, stim, C_m=0.01, monitor=None)
    region_field = None
    if field is not None:
        f = dolfinx.fem.Function(ode_space(geo.mesh))
        f.interpolate(field)
        region_field = Field(function=f, values={"low": 0, "high": 1}, source="config")
    regions = build_regions(conf.cell, geo, ode_space(geo.mesh), region_field)
    model = build_cell_model(conf.cell, tmp_path / "c", MPI.COMM_WORLD, region_ids=regions.ids)
    v_pde = None if pde is None else pde.v
    ode = build_ode(conf.solver, model, regions.markers, geo.mesh, v_pde, time, monitor=None)
    return pde, ode


def test_default_backends(tmp_path):
    pde, ode = assemble(tmp_path)
    assert isinstance(pde, beat.MonodomainModel)
    assert isinstance(ode, beat.odesolver.DolfinODESolver)


def test_multi_region_uses_multi_solver(tmp_path):
    _, ode = assemble(
        tmp_path,
        cell={"layers": {"source": "rule", "endo_markers": ["X0"], "epi_marker": "X1"}},
    )
    assert isinstance(ode, beat.odesolver.DolfinMultiODESolver)


LAYERS = {"layers": {"source": "rule", "endo_markers": ["X0"], "epi_marker": "X1"}}


@pytest.mark.parametrize(
    "backend, cell",
    [("dolfin", {}), ("dolfin", LAYERS), ("irksome", {}), ("external_operator", {})],
    ids=["dolfin", "regions", "irksome", "external_operator"],
)
def test_without_a_pde_the_ode_keeps_its_own_potential(tmp_path, backend, cell):
    if backend != "dolfin":
        pytest.importorskip("irksome" if backend == "irksome" else "dolfinx_external_operator")
    solver = {"pde": {"type": "none"}, "ode": {"type": backend}}
    pde, ode = assemble(tmp_path, solver=solver, cell=cell)
    assert pde is None
    assert ode.v_pde is ode.v_ode
    ode.v_ode.x.array[:] = 0.5
    ode.from_dolfin()
    ode.step(0.0, 0.1)
    ode.to_dolfin()
    assert np.all(ode.v_ode.x.array > 0.5)


def test_calibrate_does_not_warn_without_a_pde(tmp_path):
    """None of the slab's numerics differ from a run that has no PDE to conduct with."""
    data = minimal_config_dict(
        tmp_path,
        activation=None,
        solver={"pde": {"type": "none"}, "splitting": "godunov"},
    )
    conf = Config.model_validate(data)
    assert numerics_differences(conf, tdim=2) == []


def test_petsc_options_reach_the_pde(tmp_path):
    pde, _ = assemble(
        tmp_path,
        solver={
            "petsc_options": {"ksp_type": "gmres"},
            "pde": {"type": "theta", "linear_solver": "iterative"},
        },
    )
    assert pde.parameters["petsc_options"]["ksp_type"] == "gmres"
    assert pde.parameters["petsc_options"]["pc_type"] == "hypre"


ITERATIVE = {
    "ksp_type": "cg",
    "pc_type": "hypre",
    "pc_hypre_type": "boomeramg",
    "ksp_rtol": 1e-8,
    "ksp_initial_guess_nonzero": True,
}
LU = {"ksp_type": "preonly", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps"}


def test_build_pde_gets_the_default_options(tmp_path):
    pde, _ = assemble(tmp_path)
    assert pde.parameters["petsc_options"] == ITERATIVE


def test_set_linear_solver_direct_gives_lu(tmp_path):
    cfg = tmp_path / "config.toml"
    if MPI.COMM_WORLD.rank == 0:
        cfg.write_text(toml.dumps(minimal_config_dict(tmp_path)))
    MPI.COMM_WORLD.barrier()
    conf = load_config(cfg, sets=["solver.pde.linear_solver=direct"], environ={})
    geo = build_geometry(conf.geometry, MPI.COMM_WORLD)
    time = dolfinx.fem.Constant(geo.mesh, 0.0)
    M = build_conductivity(conf.ep, geo, conf.geometry.fibers)
    stim = stimuli_of(conf, geo, time)
    pde = build_pde(conf.solver, geo.mesh, time, M, stim, C_m=0.01, monitor=None)
    assert pde.parameters["petsc_options"] == LU


@pytest.mark.parametrize("lump_mass", [False, True])
def test_lump_mass_reaches_the_pde(tmp_path, lump_mass):
    pde, _ = assemble(tmp_path, solver={"pde": {"type": "theta", "lump_mass": lump_mass}})
    assert pde.parameters["lump_mass"] is lump_mass


def test_missing_irksome_gives_install_hint(tmp_path, monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "irksome", None)
    with pytest.raises(ConfigError, match="git\\+https://github.com/firedrakeproject/Irksome"):
        assemble(tmp_path, solver={"ode": {"type": "irksome"}})


def test_irksome_backends(tmp_path):
    pytest.importorskip("irksome")
    pde, ode = assemble(tmp_path, solver={"pde": {"type": "irksome"}, "ode": {"type": "irksome"}})
    assert isinstance(pde, beat.IrksomeMonodomainModel)
    assert isinstance(ode, beat.IrksomeODESolver)


def test_external_operator_backend(tmp_path):
    pytest.importorskip("dolfinx_external_operator")
    _, ode = assemble(tmp_path, solver={"ode": {"type": "external_operator"}})
    assert isinstance(ode, beat.ExternalOperatorODESolver)


def test_irksome_pde_gets_the_monitor(tmp_path):
    pytest.importorskip("irksome")
    data = minimal_config_dict(tmp_path)
    data["solver"].update({"pde": {"type": "irksome"}})
    conf = Config.model_validate(data)
    check_backends_available(conf.solver)
    geo = build_geometry(conf.geometry, MPI.COMM_WORLD)
    time = dolfinx.fem.Constant(geo.mesh, 0.0)
    M = build_conductivity(conf.ep, geo, conf.geometry.fibers)
    stim = stimuli_of(conf, geo, time)
    monitor = beat.PerformanceMonitor(comm=MPI.COMM_WORLD)
    pde = build_pde(conf.solver, geo.mesh, time, M, stim, C_m=0.01, monitor=monitor)
    assert pde.monitor is monitor


def test_the_explicit_diffusion_recipe_builds_and_steps_with_the_default_solver(tmp_path):
    # theta 0 with a lumped mass and a Jacobi solve, over the iterative default: the warm
    # start belongs to CG and must not reach preonly, which refuses it at the first solve
    pde, _ = assemble(
        tmp_path,
        solver={
            "petsc_options": {"ksp_type": "preonly", "pc_type": "jacobi"},
            "pde": {"type": "theta", "theta": 0.0, "lump_mass": True},
        },
    )
    assert pde.parameters["petsc_options"] == {
        "ksp_type": "preonly",
        "pc_type": "jacobi",
        "ksp_rtol": 1e-8,
    }
    pde.step((0.0, 0.01))


def test_petsc_options_choosing_lu_drop_the_iterative_keys(tmp_path):
    cfg = tmp_path / "config.toml"
    if MPI.COMM_WORLD.rank == 0:
        cfg.write_text(toml.dumps(minimal_config_dict(tmp_path)))
    MPI.COMM_WORLD.barrier()
    conf = load_config(cfg, petsc_options="-ksp_type preonly -pc_type lu", environ={})
    geo = build_geometry(conf.geometry, MPI.COMM_WORLD)
    time = dolfinx.fem.Constant(geo.mesh, 0.0)
    M = build_conductivity(conf.ep, geo, conf.geometry.fibers)
    stim = stimuli_of(conf, geo, time)
    pde = build_pde(conf.solver, geo.mesh, time, M, stim, C_m=0.01, monitor=None)
    options = pde.parameters["petsc_options"]
    assert "ksp_initial_guess_nonzero" not in options
    assert "pc_hypre_type" not in options
    assert (options["ksp_type"], options["pc_type"]) == ("preonly", "lu")
    # PETSc's own LU cannot factor a matrix distributed over several ranks
    assert options["pc_factor_mat_solver_type"] == "mumps"
    pde.step((0.0, 0.01))


def test_user_options_keep_the_keys_they_set_themselves():
    from beat.cli.solvers import layer_petsc_options

    user = {"ksp_type": "gmres", "ksp_initial_guess_nonzero": True, "pc_type": "hypre"}
    # pc_type "hypre" is the default's own, so BoomerAMG is kept
    expected = {**user, "pc_hypre_type": "boomeramg", "ksp_rtol": 1e-8}
    assert layer_petsc_options(ITERATIVE, user) == expected
    assert layer_petsc_options(ITERATIVE, {"ksp_rtol": 1e-10}) == {**ITERATIVE, "ksp_rtol": 1e-10}


def test_user_options_repeating_the_default_type_keep_its_keys():
    from beat.cli.solvers import layer_petsc_options

    # ksp_type = "cg" only to change ksp_rtol keeps the warm start
    user = {"ksp_type": "cg", "ksp_rtol": 1e-10}
    assert layer_petsc_options(ITERATIVE, user) == {**ITERATIVE, **user}
    # pc_type = "lu" over the direct default keeps MUMPS
    assert layer_petsc_options(LU, {"pc_type": "lu"}) == LU
    assert layer_petsc_options(LU, {"ksp_type": "preonly", "pc_type": "lu"}) == LU


def test_user_factorization_gets_mumps_unless_it_names_a_solver_type():
    from beat.cli.solvers import layer_petsc_options

    for pc_type in ("lu", "cholesky"):
        options = layer_petsc_options(ITERATIVE, {"ksp_type": "preonly", "pc_type": pc_type})
        assert options == {
            "ksp_type": "preonly",
            "pc_type": pc_type,
            "pc_factor_mat_solver_type": "mumps",
            "ksp_rtol": 1e-8,
        }
    user = {"pc_type": "lu", "pc_factor_mat_solver_type": "petsc"}
    assert layer_petsc_options(LU, user)["pc_factor_mat_solver_type"] == "petsc"


# --- the compiled C cell step -------------------------------------------------------------

import shutil  # noqa: E402

import numpy as np  # noqa: E402

import beat.c_backend  # noqa: E402

requires_cc = pytest.mark.skipif(
    shutil.which(beat.c_backend.default_compiler()) is None,
    reason="no C compiler",
)
requires_openmp = pytest.mark.skipif(
    shutil.which(beat.c_backend.default_compiler()) is None
    or not beat.c_backend.openmp_available(),
    reason="the C compiler does not support -fopenmp",
)


def _ode_run(tmp_path, backend, threads=1, scheme="rush_larsen_2", steps=20, cell=None, field=None):
    _, ode = assemble(
        tmp_path / backend,
        solver={"ode": {"type": "dolfin", "backend": backend, "threads": threads}},
        cell={"scheme": scheme, **(cell or {})},
        field=field,
    )
    # off rest (v = 0, h = 1 is an equilibrium of the model), so the states move
    ode.v_ode.x.array[:] = np.linspace(0.05, 0.9, ode.v_ode.x.array.size)
    ode.from_dolfin()
    start = np.array(ode.full_values)
    for i in range(steps):
        ode.step(i * 0.1, 0.1)
    values = np.array(ode.full_values)
    assert np.isfinite(values).all(), "the states blew up"
    assert not np.allclose(values, start), "the states did not move"
    return values, ode


@requires_cc
def test_c_step_matches_numpy(tmp_path):
    ref, _ = _ode_run(tmp_path, "numpy")
    got, ode = _ode_run(tmp_path, "c")
    assert type(ode._ode.fun).__name__ == "CScheme"
    np.testing.assert_allclose(got, ref, rtol=1e-12)


@requires_cc
def test_c_step_matches_numpy_in_the_regions_of_a_field(tmp_path):
    """Each region of a field steps with its own parameters, in C as in numpy."""
    cell = {
        "layers": {"source": "field", "field": "f"},
        "regions": {"high": {"parameters": {"tau_close": 50.0}}},
    }

    def field(x):
        return np.where(x[0] > 0.5, 1.0, 0.0)

    ref, _ = _ode_run(tmp_path, "numpy", cell=cell, field=field)
    got, ode = _ode_run(tmp_path, "c", cell=cell, field=field)
    assert isinstance(ode, beat.odesolver.DolfinMultiODESolver)
    assert all(type(f).__name__ == "CScheme" for f in ode.fun.values())
    np.testing.assert_allclose(got, ref, rtol=1e-12)
    # the region's parameter matters: without it the states differ
    plain, _ = _ode_run(tmp_path / "plain", "c", cell={"layers": cell["layers"]}, field=field)
    assert not np.allclose(got, plain)


@requires_cc
def test_c_step_matches_numpy_in_every_region(tmp_path):
    """Several regions share one compiled step (DolfinMultiODESolver)."""
    layers = {"layers": {"source": "rule", "endo_markers": ["X0"], "epi_marker": "X1"}}
    ref, _ = _ode_run(tmp_path, "numpy", cell=layers)
    got, ode = _ode_run(tmp_path, "c", cell=layers)
    assert isinstance(ode, beat.odesolver.DolfinMultiODESolver)
    assert all(type(f).__name__ == "CScheme" for f in ode.fun.values())
    np.testing.assert_allclose(got, ref, rtol=1e-12)


@requires_openmp
def test_c_step_is_bit_for_bit_across_threads(tmp_path):
    one, _ = _ode_run(tmp_path / "one", "c", threads=1)
    two, _ = _ode_run(tmp_path / "two", "c", threads=2)
    assert np.array_equal(one, two)


def test_threads_need_the_c_backend_and_openmp(tmp_path, monkeypatch):
    data = minimal_config_dict(tmp_path)
    data["solver"]["ode"] = {"type": "dolfin", "backend": "numpy", "threads": 2}
    with pytest.raises(ValueError, match="threads"):
        Config.model_validate(data)
    data["solver"]["ode"]["backend"] = "c"
    conf = Config.model_validate(data)
    monkeypatch.setattr(beat.c_backend, "openmp_available", lambda *a, **k: False)
    monkeypatch.setattr(shutil, "which", lambda *a, **k: "/usr/bin/cc")

    def no_geometry(*a, **k):
        raise AssertionError("a geometry was built")

    monkeypatch.setattr("beat.cli.runner.build_geometry", no_geometry)
    with pytest.raises(ConfigError, match="threads"):
        check_backends_available(conf.solver)
    # and the run refuses before it builds a geometry
    from beat.cli.runner import build_simulation

    with pytest.raises(ConfigError, match="threads"):
        build_simulation(conf)


def test_c_backend_without_a_compiler_is_refused(tmp_path, monkeypatch):
    data = minimal_config_dict(tmp_path)
    data["solver"]["ode"] = {"type": "dolfin", "backend": "c"}
    conf = Config.model_validate(data)
    monkeypatch.setattr(shutil, "which", lambda *a, **k: None)
    with pytest.raises(ConfigError, match="backend = 'c'"):
        check_backends_available(conf.solver)


def test_c_backend_is_not_physics(tmp_path):
    from beat.cli.overrides import physics_hash

    base = Config.model_validate(minimal_config_dict(tmp_path))
    data = minimal_config_dict(tmp_path)
    data["solver"]["ode"] = {"type": "dolfin", "backend": "c", "threads": 2}
    assert physics_hash(Config.model_validate(data)) == physics_hash(base)


def test_c_backend_with_stiff_states_is_refused(tmp_path):
    data = minimal_config_dict(tmp_path)
    data["solver"]["ode"] = {"type": "dolfin", "backend": "c"}
    data["cell"].update({"scheme": "hybrid_rush_larsen_2", "stiff_states": ["v"]})
    with pytest.raises(ValueError, match="stiff_states"):
        Config.model_validate(data)
