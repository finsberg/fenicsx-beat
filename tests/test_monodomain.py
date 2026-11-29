from mpi4py import MPI

import dolfinx
import numpy as np
import pytest
import ufl

import beat


@pytest.mark.parametrize(
    "M, ac_str, exact, err",
    (
        (
            0.0,
            lambda x, t: ufl.cos(2 * ufl.pi * x[0]) * ufl.cos(2 * ufl.pi * x[1]) * ufl.cos(t),
            lambda x, t: ufl.cos(2 * ufl.pi * x[0]) * ufl.cos(2 * ufl.pi * x[1]) * ufl.sin(t),
            1e-4,
        ),
        (
            1.0,
            lambda x, t: (
                ufl.cos(2 * ufl.pi * x[0])
                * ufl.cos(2 * ufl.pi * x[1])
                * (ufl.cos(t) + 8 * pow(ufl.pi, 2) * ufl.sin(t))
            ),
            lambda x, t: ufl.cos(2 * ufl.pi * x[0]) * ufl.cos(2 * ufl.pi * x[1]) * ufl.sin(t),
            2e-4,
        ),
        (
            2.0,
            lambda x, t: (
                ufl.cos(2 * ufl.pi * x[0])
                * ufl.cos(2 * ufl.pi * x[1])
                * (ufl.cos(t) + 16 * pow(ufl.pi, 2) * ufl.sin(t))
            ),
            lambda x, t: ufl.cos(2 * ufl.pi * x[0]) * ufl.cos(2 * ufl.pi * x[1]) * ufl.sin(t),
            2e-4,
        ),
    ),
)
def test_monodomain_analytic(M, ac_str, exact, err):
    N = 15

    theta = 0.5
    dt = 0.001
    T = 10 * dt

    params = dict(theta=theta)
    comm = MPI.COMM_WORLD
    mesh = dolfinx.mesh.create_unit_square(comm, N, N, dolfinx.cpp.mesh.CellType.triangle)
    time = dolfinx.fem.Constant(mesh, dolfinx.default_scalar_type(0.0))
    x = ufl.SpatialCoordinate(mesh)
    t_var = ufl.variable(time)
    I_s = ac_str(x, t_var)

    model = beat.MonodomainModel(time=time, mesh=mesh, M=M, I_s=I_s, params=params)
    res = model.solve((0, T), dt=dt)

    v_exact = ufl.replace(exact(x, t_var), {t_var: T})
    diff = res.state - v_exact
    metadata = {"quadrature_degree": 8}
    error = dolfinx.fem.form(
        ufl.inner(diff, diff) * ufl.dx(domain=mesh, metadata=metadata),
    )
    v_error = np.sqrt(mesh.comm.allreduce(dolfinx.fem.assemble_scalar(error), op=MPI.SUM))

    assert v_error < err


def test_monodomain_spatial_convergence():
    Ns = [2**level for level in (2, 3, 4, 5)]

    errors = []
    comm = MPI.COMM_WORLD
    theta = 0.5
    dt = 0.001
    T = 10 * dt
    metadata = {"quadrature_degree": 8}
    params = dict(theta=theta)  # , default_timestep=dt)
    for N in Ns:
        mesh = dolfinx.mesh.create_unit_square(comm, N, N, dolfinx.cpp.mesh.CellType.triangle)
        time = dolfinx.fem.Constant(mesh, dolfinx.default_scalar_type(0.0))
        x = ufl.SpatialCoordinate(mesh)
        t = ufl.variable(time)
        I_s = (
            ufl.cos(2 * ufl.pi * x[0])
            * ufl.cos(2 * ufl.pi * x[1])
            * (ufl.cos(t) + 8 * pow(ufl.pi, 2) * ufl.sin(t))
        )
        model = beat.MonodomainModel(time=time, mesh=mesh, M=1.0, I_s=I_s, params=params)

        v_exact = ufl.cos(2 * ufl.pi * x[0]) * ufl.cos(2 * ufl.pi * x[1]) * ufl.sin(t)
        v_exact = ufl.replace(v_exact, {t: T})

        res = model.solve((0, T), dt=dt)

        diff = res.state - v_exact

        error = dolfinx.fem.form(
            ufl.inner(diff, diff) * ufl.dx(domain=mesh, metadata=metadata),
        )
        v_error = mesh.comm.allreduce(dolfinx.fem.assemble_scalar(error), op=MPI.SUM)

        errors.append(np.sqrt(v_error))

    rates = [np.log(e1 / e2) / np.log(2) for e1, e2 in zip(errors[:-1], errors[1:])]
    assert all(rate >= 2.0 for rate in rates)


@pytest.mark.skip_in_parallel
def test_monodomain_temporal_convergence():
    errors = []
    comm = MPI.COMM_WORLD
    theta = 0.5
    T = 1.0
    N = 100

    metadata = {"quadrature_degree": 8}
    params = dict(theta=theta)  # , default_timestep=dt)
    mesh = dolfinx.mesh.create_unit_square(comm, N, N, dolfinx.cpp.mesh.CellType.triangle)
    x = ufl.SpatialCoordinate(mesh)

    v_exact = ufl.cos(2 * ufl.pi * x[0]) * ufl.cos(2 * ufl.pi * x[1]) * ufl.sin(T)

    errors = []
    dts = [1.0 / (2**level) for level in (0, 1, 2, 3)]
    for dt in dts:
        time = dolfinx.fem.Constant(mesh, dolfinx.default_scalar_type(0.0))
        t = ufl.variable(time)

        I_s = (
            ufl.cos(2 * ufl.pi * x[0])
            * ufl.cos(2 * ufl.pi * x[1])
            * (ufl.cos(t) + 8 * pow(ufl.pi, 2) * ufl.sin(t))
        )
        model = beat.MonodomainModel(time=time, mesh=mesh, M=1.0, I_s=I_s, params=params)

        res = model.solve((0, T), dt=dt)

        diff = res.state - v_exact

        error = dolfinx.fem.form(
            ufl.inner(diff, diff) * ufl.dx(domain=mesh, metadata=metadata),
        )
        v_error = mesh.comm.allreduce(dolfinx.fem.assemble_scalar(error), op=MPI.SUM)

        errors.append(np.sqrt(v_error))

    rates = [np.log(e1 / e2) / np.log(2) for e1, e2 in zip(errors[:-1], errors[1:])]
    assert all(rate >= 2.0 for rate in rates)


@pytest.mark.parametrize("theta", (0.5, 1.0))
@pytest.mark.parametrize("stimulus", (True, False))
def test_monodomain_rhs_matrix_matches_assembled_rhs(theta, stimulus):
    """B v_ + L_0 is the assembled right-hand side, also after the time step changes"""
    comm = MPI.COMM_WORLD
    mesh = dolfinx.mesh.create_unit_square(comm, 12, 12, dolfinx.cpp.mesh.CellType.triangle)
    x = ufl.SpatialCoordinate(mesh)
    # Anisotropic and varying in space, as a conductivity tensor built from fibres is
    M = ufl.as_matrix(((2.0 + x[0], 0.3 * x[1]), (0.3 * x[1], 0.5)))

    def run(rhs_matrix):
        time = dolfinx.fem.Constant(mesh, dolfinx.default_scalar_type(0.0))
        I_s = ufl.sin(3 * x[0]) * ufl.cos(time) if stimulus else None
        model = beat.MonodomainModel(
            time=time,
            mesh=mesh,
            M=M,
            I_s=I_s,
            C_m=1.5,
            params=dict(theta=theta, rhs_matrix=rhs_matrix),
        )
        model.v_.interpolate(lambda x: np.cos(np.pi * x[0]) * np.sin(np.pi * x[1]))
        model.solve((0.0, 0.05), dt=0.01)
        model.assign_previous()
        model.solve((0.05, 0.1), dt=0.025)
        return model.v.x.array.copy()

    v_matrix = run(rhs_matrix=True)
    v_assembled = run(rhs_matrix=False)
    assert np.linalg.norm(v_assembled) > 0.1
    assert np.allclose(v_matrix, v_assembled, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("theta", [0.0, 0.5])
def test_monodomain_rhs_matrix_falls_back_for_time_dependent_term_in_v(caplog, theta):
    """A stimulus linear in v_ that varies in time would leave B stale, so it is not used"""
    comm = MPI.COMM_WORLD
    mesh = dolfinx.mesh.create_unit_square(comm, 8, 8, dolfinx.cpp.mesh.CellType.triangle)

    class Model(beat.MonodomainModel):
        def _G_stim(self, w):
            return ufl.cos(10 * self.time) * self.v_ * w * self.dx

    def run(rhs_matrix):
        time = dolfinx.fem.Constant(mesh, dolfinx.default_scalar_type(0.0))
        params = dict(rhs_matrix=rhs_matrix, theta=theta)
        model = Model(time=time, mesh=mesh, M=1.0, params=params)
        assert model._rhs_B is None
        model.v_.interpolate(lambda x: np.cos(np.pi * x[0]) * np.sin(np.pi * x[1]))
        model.solve((0.0, 0.5), dt=0.05)
        return model.v.x.array.copy()

    with caplog.at_level("WARNING", logger="beat.monodomain_model"):
        v_matrix = run(rhs_matrix=True)
    assert "depends on data the system matrix does not" in caplog.text
    assert np.allclose(v_matrix, run(rhs_matrix=False), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("lump_mass", [False, True])
def test_monodomain_rhs_matrix_is_used_with_explicit_diffusion(caplog, lump_mass):
    """At theta = 0 the diffusion, and with it the conductivity and the time step, is only on the
    right-hand side. The conductivity is assumed constant in time and B is re-assembled whenever
    the time step changes, so B is still used, and gives the assembled right-hand side."""
    comm = MPI.COMM_WORLD
    mesh = dolfinx.mesh.create_unit_square(comm, 8, 8, dolfinx.cpp.mesh.CellType.triangle)
    x = ufl.SpatialCoordinate(mesh)
    # An anisotropic tensor from a fibre field, as beat.conductivities builds it
    V_f = dolfinx.fem.functionspace(mesh, ("Lagrange", 1, (2,)))
    f0 = dolfinx.fem.Function(V_f)
    f0.interpolate(lambda x: np.vstack([np.cos(x[1]), np.sin(x[1])]))
    sigma_l = dolfinx.fem.Constant(mesh, dolfinx.default_scalar_type(0.02))
    sigma_t = dolfinx.fem.Constant(mesh, dolfinx.default_scalar_type(0.005))
    M = sigma_t * ufl.Identity(2) + (sigma_l - sigma_t) * ufl.outer(f0, f0)

    def run(rhs_matrix):
        time = dolfinx.fem.Constant(mesh, dolfinx.default_scalar_type(0.0))
        model = beat.MonodomainModel(
            time=time,
            mesh=mesh,
            M=M,
            C_m=0.5,
            I_s=ufl.sin(3 * x[0]) * ufl.cos(time),
            params=dict(rhs_matrix=rhs_matrix, theta=0.0, lump_mass=lump_mass),
        )
        assert (model._rhs_B is not None) == rhs_matrix
        model.v_.interpolate(lambda x: np.cos(np.pi * x[0]) * np.sin(np.pi * x[1]))
        model.solve((0.0, 0.2), dt=0.02)
        model.assign_previous()
        model.solve((0.2, 0.3), dt=0.01)  # a new time step: B must follow it
        return model.v.x.array.copy()

    with caplog.at_level("WARNING", logger="beat.monodomain_model"):
        v_matrix = run(rhs_matrix=True)
    assert "assembling the right-hand side every step" not in caplog.text
    v_assembled = run(rhs_matrix=False)
    assert np.linalg.norm(v_assembled) > 0.1
    assert np.allclose(v_matrix, v_assembled, rtol=1e-12, atol=1e-12)


def test_monodomain_rhs_matrix_matches_assembled_rhs_with_dirichlet_bcs():
    """B is assembled without boundary conditions, and still gives the assembled right-hand side"""
    comm = MPI.COMM_WORLD
    mesh = dolfinx.mesh.create_unit_square(comm, 8, 8, dolfinx.cpp.mesh.CellType.triangle)
    x = ufl.SpatialCoordinate(mesh)

    def bcs(model):
        fdim = mesh.topology.dim - 1
        facets = dolfinx.mesh.locate_entities_boundary(
            mesh,
            fdim,
            lambda x: np.isclose(x[0], 0.0),
        )
        dofs = dolfinx.fem.locate_dofs_topological(model.V, fdim, facets)
        return [dolfinx.fem.dirichletbc(dolfinx.default_scalar_type(0.3), dofs, model.V)]

    def run(rhs_matrix):
        time = dolfinx.fem.Constant(mesh, dolfinx.default_scalar_type(0.0))
        model = beat.MonodomainModel(
            time=time,
            mesh=mesh,
            M=1.0,
            I_s=ufl.sin(3 * x[0]) * ufl.cos(time),
            bcs=bcs,
            params=dict(rhs_matrix=rhs_matrix),
        )
        assert (model._rhs_B is not None) == rhs_matrix
        # Nonzero on the constrained boundary, so the lifting has something to move
        model.v_.interpolate(lambda x: np.cos(np.pi * x[0]) * np.sin(np.pi * x[1]))
        model.solve((0.0, 0.5), dt=0.05)
        return model.v.x.array.copy()

    v_matrix = run(rhs_matrix=True)
    v_assembled = run(rhs_matrix=False)
    assert np.linalg.norm(v_assembled) > 0.1
    assert np.allclose(v_matrix, v_assembled, rtol=1e-12, atol=1e-12)


def test_monodomain_rhs_matrix_falls_back_for_rhs_not_affine_in_v(caplog):
    """A right-hand side that is not affine in v_ has no B, so it is assembled every step"""
    comm = MPI.COMM_WORLD
    mesh = dolfinx.mesh.create_unit_square(comm, 8, 8, dolfinx.cpp.mesh.CellType.triangle)

    class Model(beat.MonodomainModel):
        def _G_stim(self, w):
            return self.v_**2 * w * self.dx

    def run(rhs_matrix):
        time = dolfinx.fem.Constant(mesh, dolfinx.default_scalar_type(0.0))
        model = Model(time=time, mesh=mesh, M=1.0, params=dict(rhs_matrix=rhs_matrix))
        assert model._rhs_B is None
        model.v_.interpolate(lambda x: np.cos(np.pi * x[0]) * np.sin(np.pi * x[1]))
        model.solve((0.0, 0.5), dt=0.05)
        return model.v.x.array.copy()

    with caplog.at_level("WARNING", logger="beat.monodomain_model"):
        v_matrix = run(rhs_matrix=True)
    assert "not affine in v_" in caplog.text
    assert np.allclose(v_matrix, run(rhs_matrix=False), rtol=1e-12, atol=1e-12)
