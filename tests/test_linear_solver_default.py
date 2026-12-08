"""The monodomain model's default linear solver: CG + BoomerAMG with a warm start."""

from mpi4py import MPI
from petsc4py import PETSc

import dolfinx
import numpy as np
import pytest

import beat
import beat.base_model
from beat.activation import ActivationTracker
from beat.conductivities import define_conductivity_tensor
from beat.geometry import get_3D_slab_mesh
from beat.odesolver import DolfinODESolver
from beat.stimulation import define_stimulus
from beat.units import ureg

try:
    # Irksome must be imported before any UFL form is processed (see tests/test_cli_solvers.py)
    import irksome
except ImportError:
    irksome = None

CG_AMG = {
    "ksp_type": "cg",
    "pc_type": "hypre",
    "pc_hypre_type": "boomeramg",
    "ksp_rtol": 1e-8,
    "ksp_initial_guess_nonzero": True,
}
LU = beat.MonodomainModel.default_parameters("direct")["petsc_options"]

# The bistable (Nagumo) cell of test_conduction_velocity.py
V_REST, V_C, V_PEAK, K = -85.0, -60.0, 30.0, 1e-4
C_M = 0.01  # 1 uF/cm^2 in uF/mm^2


def bistable(states, t, parameters, dt):
    v = states[0]
    return (v - dt * K * (v - V_REST) * (v - V_C) * (v - V_PEAK))[None, :]


def test_monodomain_defaults_to_cg_amg_warm_start():
    assert beat.MonodomainModel.default_parameters()["petsc_options"] == CG_AMG


def test_lu_stays_where_cg_does_not_apply():
    assert LU == {"ksp_type": "preonly", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps"}
    for Model in (beat.base_model.BaseModel, beat.BidomainModel, beat.IrksomeMonodomainModel):
        assert Model.default_parameters()["petsc_options"] == LU, Model


def slab_activation_times(params, comm=MPI.COMM_WORLD, dt=0.05, t_max=40.0):
    """Activation times of a plane wave along a slab, and whether every node activated.

    The wave reaches the far end at about 33.1 ms (about 0.12 mm/ms), so ``t_max`` is 40 ms.
    """
    domain = get_3D_slab_mesh(comm, 0.25, 5.0, 0.5, 0.5)
    conductivities = beat.conductivities.default_conductivities("Bishop")
    f0 = dolfinx.fem.Constant(domain, np.array([1.0, 0.0, 0.0]))
    M = define_conductivity_tensor(f0=f0, **conductivities)
    chi = conductivities["chi"]
    cells = dolfinx.mesh.locate_entities(domain, 3, lambda x: x[0] <= 1.0 + 1e-8)
    tags = dolfinx.mesh.meshtags(domain, 3, cells, np.full(len(cells), 1, dtype=np.int32))
    time = dolfinx.fem.Constant(domain, dolfinx.default_scalar_type(0.0))
    I_s = define_stimulus(
        mesh=domain,
        chi=chi,
        time=time,
        subdomain_data=tags,
        marker=1,
        mesh_unit="mm",
        duration=2.0,
        amplitude=(ureg.Quantity(50.0, "uA/cm**2") * chi).to("uA/cm**3"),
    )
    pde = beat.MonodomainModel(
        time=time,
        mesh=domain,
        M=M,
        I_s=I_s,
        C_m=C_M,
        dx=I_s.dZ,
        params=params,
    )
    V = dolfinx.fem.functionspace(domain, ("P", 1))
    num_points = V.dofmap.index_map.size_local + V.dofmap.index_map.num_ghosts
    ode = DolfinODESolver(
        v_ode=dolfinx.fem.Function(V),
        v_pde=pde.state,
        fun=bistable,
        init_states=np.full((1, num_points), V_REST),
        parameters=np.array([]),
        num_states=1,
        v_index=0,
    )
    solver = beat.SplittingSolver(pde=pde, ode=ode)
    tracker = ActivationTracker(solver.v, method="threshold", threshold=-30.0)
    n_owned = solver.v.function_space.dofmap.index_map.size_local
    step = 0
    all_activated = False
    while step * dt < t_max - 1e-9:
        solver.step((step * dt, (step + 1) * dt))
        step += 1
        tracker.update(step * dt)
        missing = int(np.isnan(tracker.t_a.x.array[:n_owned]).sum())
        if comm.allreduce(missing, op=MPI.SUM) == 0:
            all_activated = True
            break
    return tracker.t_a.x.array[:n_owned].copy(), all_activated


def test_cg_amg_matches_lu_on_a_slab():
    """The default (CG + BoomerAMG, warm start, ksp_rtol 1e-8) gives the activation times of LU.

    Measured maximum of ``|t_a(default) - t_a(LU)|`` over the nodes: 1.1e-6 ms serially and
    7.1e-7 ms on 2 ranks (2026-12-08).
    """
    comm = MPI.COMM_WORLD
    t_default, done_default = slab_activation_times(None, comm=comm)
    t_lu, done_lu = slab_activation_times({"petsc_options": LU}, comm=comm)
    assert done_default and done_lu
    assert np.array_equal(np.isnan(t_default), np.isnan(t_lu))
    difference = comm.allreduce(float(np.max(np.abs(t_default - t_lu), initial=0.0)), op=MPI.MAX)
    print(f"max |t_a(default) - t_a(LU)| = {difference:.3e} ms")
    assert difference < 1e-3


def test_a_default_monodomain_model_builds_cg_amg_warm_start():
    # The options are read by the KSP before beat removes them from PETSc's database.
    mesh = dolfinx.mesh.create_unit_square(MPI.COMM_WORLD, 2, 2)
    model = beat.MonodomainModel(time=dolfinx.fem.Constant(mesh, 0.0), mesh=mesh, M=1.0)
    ksp = model._solver.solver
    assert ksp.getType() == "cg"
    assert ksp.getPC().getType() == "hypre"
    assert ksp.getTolerances()[0] == 1e-8
    assert ksp.getInitialGuessNonzero()


def _irksome():
    if irksome is None:
        pytest.skip("irksome is not installed")
    return irksome


def _build(kind, mesh, params=None):
    time = dolfinx.fem.Constant(mesh, 0.0)
    if kind == "monodomain":
        return beat.MonodomainModel(time=time, mesh=mesh, M=1.0, params=params)
    if kind == "bidomain":
        return beat.BidomainModel(time=time, mesh=mesh, M_i=1.0, M_e=1.0, params=params)
    return beat.IrksomeMonodomainModel(
        time=time,
        mesh=mesh,
        M=1.0,
        butcher_tableau=_irksome().GaussLegendre(1),
        params=params,
    )


@pytest.mark.parametrize("kind", ["monodomain", "bidomain", "irksome"])
def test_a_petsc_without_hypre_is_refused_at_construction(monkeypatch, kind):
    if kind == "irksome":
        _irksome()
    # petsc4py's ``PETSc.Sys`` is an immutable extension type, so the check's own wrapper is
    # replaced instead of ``PETSc.Sys.hasExternalPackage``.
    monkeypatch.setattr(
        beat.base_model,
        "_has_external_package",
        lambda name: name != "hypre",
    )
    mesh = dolfinx.mesh.create_unit_square(MPI.COMM_WORLD, 2, 2)
    # The monodomain model asks for hypre by default; the others only when told to.
    hypre = None if kind == "monodomain" else {"petsc_options": CG_AMG}
    with pytest.raises(RuntimeError, match='linear_solver = "direct"'):
        _build(kind, mesh, hypre)
    _build(kind, mesh, {"petsc_options": LU})


def test_a_later_model_does_not_inherit_the_options_of_an_earlier_one():
    # dolfinx's LinearProblem leaves its options in PETSc's database under the prefix every
    # model of a class shares, so without clean-up an LU model built after a CG one would
    # inherit the warm start, which ``preonly`` refuses at the first solve.
    mesh = dolfinx.mesh.create_unit_square(MPI.COMM_WORLD, 2, 2)
    beat.MonodomainModel(time=dolfinx.fem.Constant(mesh, 0.0), mesh=mesh, M=1.0)
    lu = beat.MonodomainModel(
        time=dolfinx.fem.Constant(mesh, 0.0),
        mesh=mesh,
        M=1.0,
        params={"petsc_options": LU},
    )
    assert lu._solver.solver.getType() == "preonly"
    assert not lu._solver.solver.getInitialGuessNonzero()
    lu.step((0.0, 0.1))


def test_an_irksome_model_does_not_leave_its_options_behind():
    _irksome()
    mesh = dolfinx.mesh.create_unit_square(MPI.COMM_WORLD, 2, 2)

    def build(petsc_options):
        return beat.IrksomeMonodomainModel(
            time=dolfinx.fem.Constant(mesh, 0.0),
            mesh=mesh,
            M=1.0,
            butcher_tableau=irksome.GaussLegendre(1),
            params={"petsc_options": petsc_options},
        )

    cg = build(CG_AMG)
    prefix = cg.stepper.solver.snes.getKSP().getOptionsPrefix()
    assert cg.stepper.solver.snes.getKSP().getInitialGuessNonzero()
    options = PETSc.Options()
    assert not [key for key in CG_AMG if options.hasName(f"{prefix}{key}")]
    lu = build(LU)
    ksp = lu.stepper.solver.snes.getKSP()
    assert ksp.getType() == "preonly"
    assert not ksp.getInitialGuessNonzero()
    lu.step((0.0, 0.1))
