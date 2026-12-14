"""Mass lumping in the PDE models (the ``lump_mass`` parameter)."""

import functools

from mpi4py import MPI
from petsc4py import PETSc

import basix
import dolfinx
import dolfinx.fem.petsc
import numpy as np
import pytest
import ufl

import beat
from beat.activation import ActivationTracker
from beat.odesolver import DolfinODESolver

try:
    # Irksome must be imported before any UFL form is processed (see tests/test_cli_solvers.py)
    import irksome
except ImportError:
    irksome = None


# Where a model is compared against an LU-solved reference at a tolerance below CG's
# ksp_rtol, its monodomain is pinned to LU.
LU = beat.MonodomainModel.default_parameters("direct")["petsc_options"]


def box():
    return dolfinx.mesh.create_box(MPI.COMM_WORLD, [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], [3, 3, 3])


def curved_annulus(n=4):
    """A quarter annulus with a quadratic (curved) geometry, carrying P1 unknowns."""
    ce = basix.ufl.element("Lagrange", "triangle", 2, shape=(2,))
    if MPI.COMM_WORLD.rank == 0:
        square = dolfinx.mesh.create_unit_square(MPI.COMM_SELF, n, n)
        V2 = dolfinx.fem.functionspace(square, ("Lagrange", 2, (2,)))
        X = V2.tabulate_dof_coordinates()[:, :2]
        r, angle = 1.0 + X[:, 0], X[:, 1] * np.pi / 2
        x = np.c_[r * np.cos(angle), r * np.sin(angle)]
        cells = V2.dofmap.list.astype(np.int64)
    else:
        x = np.zeros((0, 2))
        cells = np.zeros((0, 6), dtype=np.int64)
    return dolfinx.mesh.create_mesh(MPI.COMM_WORLD, cells, ce, x)


def distorted_quads():
    """Quadrilaterals that are not parallelograms: their Jacobian varies within the cell."""
    mesh = dolfinx.mesh.create_unit_square(
        MPI.COMM_WORLD,
        4,
        4,
        dolfinx.mesh.CellType.quadrilateral,
    )
    x = mesh.geometry.x
    x[:, 0] += 0.1 * np.sin(np.pi * x[:, 0]) * np.sin(3 * np.pi * x[:, 1])
    return mesh


def norm(values: np.ndarray) -> float:
    """The global 2-norm of a vector given by its owned entries on each rank."""
    return float(np.sqrt(MPI.COMM_WORLD.allreduce(np.sum(values**2), op=MPI.SUM)))


def consistent_row_sums(V) -> np.ndarray:
    """The owned row sums of the consistent P1 mass matrix."""
    u, w = ufl.TrialFunction(V), ufl.TestFunction(V)
    M = dolfinx.fem.petsc.assemble_matrix(dolfinx.fem.form(u * w * ufl.dx))
    M.assemble()
    ones, row_sums = M.createVecRight(), M.createVecLeft()
    ones.set(1.0)
    M.mult(ones, row_sums)
    return row_sums.array.copy()


def off_diagonal_action(A: PETSc.Mat) -> tuple[float, float]:
    """For a random x, the norms of (A - diag(A)) x and of diag(A) x."""
    x, y = A.createVecRight(), A.createVecLeft()
    x.setRandom()
    A.mult(x, y)
    diagonal_x = A.getDiagonal().array * x.array
    return norm(y.array - diagonal_x), norm(diagonal_x)


@pytest.mark.parametrize(
    "make_mesh",
    [box, curved_annulus, distorted_quads],
    ids=["box", "curved", "distorted-quads"],
)
def test_lumped_mass_is_the_diagonal_of_row_sums(make_mesh):
    """Without diffusion the system matrix and the right-hand side matrix are C_m times the
    mass matrix, which must be the row-sum lumped one -- also on curved cells, where a plain
    vertex quadrature rule is not."""
    mesh = make_mesh()
    C_m = 0.7
    time = dolfinx.fem.Constant(mesh, 0.0)
    model = beat.MonodomainModel(
        time=time,
        mesh=mesh,
        M=0.0,
        C_m=C_m,
        params={"lump_mass": True},
    )
    expected = C_m * consistent_row_sums(model.V)

    assert model._rhs_B is not None
    for A in (model._solver.A, model._rhs_B[1]):
        off_diagonal, diagonal = off_diagonal_action(A)
        assert off_diagonal <= 1e-14 * diagonal
        assert norm(A.getDiagonal().array - expected) <= 1e-13 * norm(expected)


def test_consistent_mass_is_the_default():
    mesh = box()
    model = beat.MonodomainModel(time=dolfinx.fem.Constant(mesh, 0.0), mesh=mesh, M=0.0)
    assert model.parameters["lump_mass"] is False
    off_diagonal, diagonal = off_diagonal_action(model._solver.A)
    assert off_diagonal > 0.1 * diagonal


@functools.cache
def _unit_square_8():
    """The unit square of ``stimulated_square``, built once for the whole module.

    Tests compare (or copy) ``x.array`` between objects built on it, entry by entry. That holds
    only on one mesh: in parallel two builds of a mesh can be partitioned and numbered
    differently (dolfinx 0.12 with OpenMPI does so between calls).
    """
    return dolfinx.mesh.create_unit_square(MPI.COMM_WORLD, 8, 8)


@pytest.fixture(autouse=True, scope="module")
def _free_shared_meshes():
    yield
    _unit_square_8.cache_clear()


def stimulated_square():
    mesh = _unit_square_8()
    time = dolfinx.fem.Constant(mesh, 0.0)
    x = ufl.SpatialCoordinate(mesh)
    # Smooth: a discontinuous stimulus is integrated differently by the two right-hand side paths
    I_s = x[0] * (1.0 - x[0]) * ufl.sin(time)
    return mesh, time, I_s


def initial_v(x):
    return np.cos(np.pi * x[0]) * np.cos(2 * np.pi * x[1])


def run_model(params, steps=5, dt=0.1):
    mesh, time, I_s = stimulated_square()
    model = beat.MonodomainModel(time=time, mesh=mesh, M=0.3, I_s=I_s, C_m=1.5, params=params)
    model.v_.interpolate(initial_v)
    for i in range(steps):
        if i > 0:
            model.assign_previous()
        model.step((i * dt, (i + 1) * dt))
    return model.v.x.array.copy()


def test_default_matches_the_consistent_theta_scheme():
    """With ``lump_mass`` unset the model solves the consistent-mass theta scheme, step for step
    the same as the forms written out by hand."""
    steps, dt, theta, C_m, M = 5, 0.1, 0.5, 1.5, 0.3
    v_model = run_model({"petsc_options": LU}, steps=steps, dt=dt)

    mesh, time, I_s = stimulated_square()
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    v_old, v_new = dolfinx.fem.Function(V), dolfinx.fem.Function(V)
    v_old.interpolate(initial_v)
    v, w = ufl.TrialFunction(V), ufl.TestFunction(V)
    v_mid = theta * v + (1 - theta) * v_old
    G = (C_m * (v - v_old) * w + dt * M * ufl.inner(ufl.grad(v_mid), ufl.grad(w))) * ufl.dx
    G -= dt * I_s * w * ufl.dx
    a, L = ufl.system(G)
    problem = dolfinx.fem.petsc.LinearProblem(
        a,
        L,
        u=v_new,
        petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
        petsc_options_prefix="test_lump_mass_reference_",
    )
    for i in range(steps):
        time.value = (i + theta) * dt
        problem.solve()
        v_old.x.array[:] = v_new.x.array

    assert np.allclose(v_model, v_new.x.array, rtol=1e-12, atol=1e-12)
    assert not np.allclose(
        v_model,
        run_model({"lump_mass": True, "petsc_options": LU}, steps=steps, dt=dt),
    )


def test_rhs_matrix_gives_the_same_lumped_solution():
    lumped = run_model({"lump_mass": True, "rhs_matrix": True})
    assert np.allclose(
        lumped,
        run_model({"lump_mass": True, "rhs_matrix": False}),
        rtol=1e-12,
        atol=1e-12,
    )
    assert not np.allclose(lumped, run_model({"lump_mass": False}))


# A bistable (Nagumo) cell, dv/dt = -K (v - V_REST)(v - V_C)(v - V_PEAK): a travelling front
V_REST, V_C, V_PEAK, K = -85.0, -60.0, 30.0, 1e-4
LENGTH = 10.0


def bistable(states, t, parameters, dt):
    v = states[0]
    return (v - dt * K * (v - V_REST) * (v - V_C) * (v - V_PEAK))[None, :]


def far_end_activation(lump_mass: bool) -> float:
    """Activation time at x = LENGTH of a front started at x < 3 on a slab with 1 mm elements,
    coarse for this front (about 0.4 mm thick). Converged, it arrives at about 45.5 ms."""
    mesh = dolfinx.mesh.create_rectangle(
        MPI.COMM_WORLD,
        [[0.0, 0.0], [LENGTH, 1.0]],
        [10, 2],
    )
    time = dolfinx.fem.Constant(mesh, 0.0)
    pde = beat.MonodomainModel(
        time=time,
        mesh=mesh,
        M=0.001,
        C_m=0.01,
        params={"lump_mass": lump_mass},
    )
    V = pde.V
    v0 = dolfinx.fem.Function(V)
    v0.interpolate(lambda x: np.where(x[0] < 3.0, V_PEAK, V_REST))
    ode = DolfinODESolver(
        v_ode=dolfinx.fem.Function(V),
        v_pde=pde.state,
        init_states=v0.x.array[None, :].copy(),
        parameters=np.array([]),
        fun=bistable,
        num_states=1,
        v_index=0,
    )
    solver = beat.SplittingSolver(pde=pde, ode=ode)
    tracker = ActivationTracker(pde.state, method="threshold", threshold=-30.0)
    far = V.tabulate_dof_coordinates()[:, 0] > LENGTH - 1e-8
    t, dt = 0.0, 0.05
    while t < 80.0:
        solver.step((t, t + dt))
        t += dt
        tracker.update(t)
    # Not activated (NaN) counts as never, on every rank
    local = np.nan_to_num(tracker.t_a.x.array[far], nan=np.inf)
    t_far = mesh.comm.allreduce(local.max() if local.size else -np.inf, op=MPI.MAX)
    assert np.isfinite(t_far), "the front never reached the far end"
    return t_far


def test_lumping_delays_activation_on_a_coarse_mesh():
    """Niederer et al. (2011), Section 6, and openCARP: with lumping, activation is later on
    coarse meshes."""
    consistent = far_end_activation(lump_mass=False)
    lumped = far_end_activation(lump_mass=True)
    assert lumped > 1.1 * consistent, (consistent, lumped)


def test_bidomain_lumped_reduces_to_lumped_monodomain():
    """At equal anisotropy ratio the lumped bidomain model collapses onto the lumped monodomain
    model, as the consistent ones do onto each other."""
    lam, dt = 2.5, 0.05
    mesh = dolfinx.mesh.create_unit_square(MPI.COMM_WORLD, 8, 8)
    time = dolfinx.fem.Constant(mesh, 0.0)

    def make(Model, lump_mass, **conductivity):
        params = {"lump_mass": lump_mass, "petsc_options": LU}
        model = Model(time=time, mesh=mesh, params=params, **conductivity)
        model.v_.interpolate(initial_v)
        return model

    bidomain = make(beat.BidomainModel, True, M_i=1.0, M_e=lam)
    lumped = make(beat.MonodomainModel, True, M=lam / (1.0 + lam))
    consistent = make(beat.MonodomainModel, False, M=lam / (1.0 + lam))
    for step in range(3):
        for model in (bidomain, lumped, consistent):
            if step > 0:
                model.assign_previous()
            model.step((step * dt, (step + 1) * dt))
    assert np.allclose(bidomain.v.x.array, lumped.v.x.array, rtol=1e-10, atol=1e-10)
    assert not np.allclose(bidomain.v.x.array, consistent.v.x.array, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("Model", [beat.MonodomainModel, beat.BidomainModel])
@pytest.mark.parametrize("params", [{"degree": 2}, {"family": "DG"}])
def test_lumping_needs_p1_lagrange(Model, params):
    mesh = dolfinx.mesh.create_unit_square(MPI.COMM_WORLD, 2, 2)
    conductivity = {"M": 1.0} if Model is beat.MonodomainModel else {"M_i": 1.0, "M_e": 1.0}
    with pytest.raises(ValueError, match="lump_mass"):
        Model(
            time=dolfinx.fem.Constant(mesh, 0.0),
            mesh=mesh,
            params={"lump_mass": True, **params},
            **conductivity,
        )


def test_irksome_model_rejects_lumping():
    if irksome is None:
        pytest.skip("irksome is not installed")
    mesh = dolfinx.mesh.create_unit_square(MPI.COMM_WORLD, 2, 2)
    with pytest.raises(NotImplementedError, match="lump_mass"):
        beat.IrksomeMonodomainModel(
            time=dolfinx.fem.Constant(mesh, 0.0),
            mesh=mesh,
            M=1.0,
            butcher_tableau=irksome.RadauIIA(1),
            params={"lump_mass": True},
        )
