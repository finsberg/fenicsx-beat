from mpi4py import MPI

import dolfinx
import pytest
import toml
from cli_helpers import minimal_config_dict

import beat
from beat.cli.cellmodel import build_cell_model, build_region_markers
from beat.cli.config import Config, ConfigError
from beat.cli.geometry import build_conductivity, build_geometry
from beat.cli.overrides import load_config
from beat.cli.solvers import build_ode, build_pde, check_backends_available, ode_space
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


def assemble(tmp_path, solver=None, cell=None):
    data = minimal_config_dict(tmp_path)
    if solver:
        data["solver"].update(solver)
    if cell:
        data["cell"].update(cell)
    conf = Config.model_validate(data)
    check_backends_available(conf.solver)
    geo = build_geometry(conf.geometry, MPI.COMM_WORLD)
    time = dolfinx.fem.Constant(geo.mesh, 0.0)
    M = build_conductivity(conf.ep, geo, conf.geometry.fibers)
    stim = build_stimuli(conf.stimulus, geo, conf.ep, time, "mm", conf.solver.t_end_ms())
    pde = build_pde(conf.solver, geo.mesh, time, M, stim, C_m=0.01, monitor=None)
    model = build_cell_model(conf.cell, tmp_path / "c", MPI.COMM_WORLD)
    markers = build_region_markers(conf.cell, geo, ode_space(geo.mesh))
    ode = build_ode(conf.solver, model, markers, pde, time, monitor=None)
    return pde, ode


def test_default_backends(tmp_path):
    pde, ode = assemble(tmp_path)
    assert isinstance(pde, beat.MonodomainModel)
    assert isinstance(ode, beat.odesolver.DolfinODESolver)


def test_multi_region_uses_multi_solver(tmp_path):
    _, ode = assemble(
        tmp_path,
        cell={"layers": {"method": "transmural", "endo_markers": ["X0"], "epi_marker": "X1"}},
    )
    assert isinstance(ode, beat.odesolver.DolfinMultiODESolver)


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
    stim = build_stimuli(conf.stimulus, geo, conf.ep, time, "mm", conf.solver.t_end_ms())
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
    stim = build_stimuli(conf.stimulus, geo, conf.ep, time, "mm", conf.solver.t_end_ms())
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
    stim = build_stimuli(conf.stimulus, geo, conf.ep, time, "mm", conf.solver.t_end_ms())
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
